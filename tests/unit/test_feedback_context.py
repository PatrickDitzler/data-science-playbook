"""Tests for summary tables, the question parser, context packs, and their scores."""

import pytest

from dskit.feedback import clean, context, readers, score, signal, store, synth, tag


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("world")
    made = synth.generate(folder, 500, seed=4)
    documents, segments = readers.read_all(made["exports"])
    releases = readers.read_releases(made["exports"])
    truth = score.read_truth(made["truth"])
    path = store.load(folder / "store.sqlite", documents, segments)
    assert store.add_releases(path, releases) == len(releases) > 3
    found = clean.passages(documents, segments, "rules")
    store.add_passages(path, found)
    marks = signal.rule_scores([p["text"] for p in found])
    store.add_marks(path, signal.RULES_NAME, signal.RULES_VERSION,
                    dict(zip([p["id"] for p in found], marks, strict=True)))  # fmt: skip
    taxonomy = tag.load_taxonomy(tag.write_taxonomy(folder / "taxonomy.csv"))
    rows = score.passage_paths(found, truth, {d["id"] for d in documents})
    channel = tag.NgramChannel().fit(*zip(*rows, strict=True))
    run_id, tags, _ = tag.run(path, channel, found, taxonomy, "rules")
    cut = {"category": 0.3, "subcategory": 0.3, "second": 0.6}
    items = tag.roll_up(found, tags, sorted(d["id"] for d in documents), cut)
    item_run = tag.save_roll_up(path, run_id, items, cut, taxonomy, "rules")
    data = context.load(path, item_run, taxonomy)
    return data, documents, releases, truth, path


def test_releases_are_read_and_stored(world):
    data, _, releases, _, _ = world
    assert list(data.releases["version"]) == [r["version"] for r in releases]
    assert releases == sorted(releases, key=lambda r: r["released_on"])


def test_filters_narrow_the_items(world):
    data, *_ = world
    tickets = context.apply(data, context.Filters(source_types=("support ticket",)))
    assert len(tickets) and set(tickets["source_type"]) == {"support ticket"}
    slow = context.apply(data, context.Filters(source_types=("support ticket",), slow=True))
    assert 0 < len(slow) < len(tickets)
    late = context.apply(data, context.Filters(start="2026-06-01"))
    assert (late["created_at"] >= "2026-06-01").all()
    asks = context.apply(data, context.Filters(kind="request"))
    assert 0 < len(asks) < len(data.items)
    node = context.node_counts(data.items).index[0]
    on_node = context.apply(data, context.Filters(nodes=(node,)))
    assert all(any(node in path for path in paths) for paths in on_node["paths"])
    assert context.Filters().describe() == ["no filters: every item"]


def test_summary_tables(world):
    data, *_ = world
    tables = context.summarize(data, context.Filters(source_types=("support ticket",)))
    assert set(tables) == {"nodes", "sources", "segments", "help desk"}
    nodes = tables["nodes"]
    assert nodes["items"].is_monotonic_decreasing
    assert (nodes["change"] == nodes["later period"] - nodes["earlier period"]).all()
    assert {"median hours to resolve", "mean touches"} <= set(tables["help desk"].columns)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What are the current pain points since the last release?",
         {"kind": "problem", "start": True}),
        ("What are the most frequent requests in sales demos?",
         {"kind": "request", "source_types": ("sales call",)}),
        ("Which support tickets are slow to resolve?",
         {"slow": True, "source_types": ("support ticket",)}),
        ("What do enterprise customers on the free plan want?",
         {"segments": ("enterprise",), "plans": ("free",), "kind": "request"}),
        ("What are the problems with dashboards?", {"nodes": ("Dashboards",)}),
    ],
)  # fmt: skip
def test_the_parser_reads_plain_phrases(world, question, expected):
    data, *_ = world
    reading = context.parse(question, data)
    for key, value in expected.items():
        got = getattr(reading.filters, key)
        assert bool(got) if value is True else got == value, (key, got)
    assert reading.ignored == []


@pytest.mark.parametrize(
    "question",
    ["What do customers say about API calls?", "Which customers want SSO support?",
     "What do people say about email notifications?", "What is wrong with the board view?"],
)  # fmt: skip
def test_topic_words_are_not_read_as_sources(world, question):
    data, *_ = world
    filters = context.parse(question, data).filters
    assert not filters.source_types and not filters.origin_channels


def test_two_kinds_mean_no_kind_filter(world):
    data, *_ = world
    reading = context.parse("What problems and requests come up with exports?", data)
    assert reading.filters.kind is None
    assert any("no kind filter" in part for part in reading.read)


def test_the_parser_says_what_it_ignored(world):
    data, *_ = world
    reading = context.parse("What about the weather in Lisbon?", data)
    assert reading.ignored == ["weather", "lisbon"]
    assert reading.filters == context.Filters()


@pytest.mark.parametrize("budget", [200, 600])
def test_a_pack_fits_its_budget_and_says_what_it_leaves_out(world, budget):
    data, *_ = world
    pack = context.context_pack(data, "What are the most frequent requests in sales demos?",
                                budget)  # fmt: skip
    assert pack.tokens <= budget
    assert pack.text.startswith("Question: ") and "Read as: " in pack.text
    assert "Filters: " in pack.text and "left out" in pack.text
    assert f"Matched {pack.matched:,} items" in pack.text
    assert pack.nodes and pack.nodes[0] in pack.text
    quoted_items = {line.rsplit("/", 1)[-1] for line in pack.text.splitlines()
                    if line.startswith("   - ")}  # fmt: skip
    assert f"quotes {pack.passages} passages from {len(quoted_items)} items" in pack.text
    assert "@" not in pack.text  # contact details are masked
    bigger = context.context_pack(data, "What are the most frequent requests in sales demos?",
                                  budget * 3)  # fmt: skip
    assert len(bigger.nodes) >= len(pack.nodes) and bigger.passages >= pack.passages


def test_a_pack_takes_filters_and_a_reader(world):
    data, *_ = world
    filters = context.Filters(source_types=("survey answer",))
    pack = context.context_pack(data, filters, 400)
    assert pack.text.startswith("Filters: source type: survey answer")
    calls = []

    def reader(question, data):
        calls.append(question)
        return context.Reading(question, filters, ["read by a stand-in"])

    pack = context.context_pack(data, "anything", 400, reader=reader)
    assert calls == ["anything"] and "read by a stand-in" in pack.text
    empty = context.context_pack(data, context.Filters(start="2030-01-01"), 400)
    assert empty.matched == 0 and "No items match" in empty.text


def test_a_pack_drops_near_duplicates():
    assert context._similar(
        "the chart shows zero for last week", "The chart shows zero for last week!"
    )
    assert not context._similar("the chart shows zero", "invoices miss our tax number")


def test_the_baseline_and_the_costs(world):
    data, _, _, _, path = world
    recent = context.recent_pack(data, 300)
    assert recent.tokens <= 300 and recent.passages > 0 and recent.nodes
    costs = context.costs(data, path, data.items.index[:50])
    assert costs["raw documents"] > costs["cleaned passages"] > 0


def test_questions_have_known_answers(world):
    _, documents, releases, truth, _ = world
    assert len(score.QUESTIONS) >= 15
    for question, reading in score.QUESTIONS:
        expected = score.expected_nodes(reading, truth, documents, releases)
        assert len(expected) == (0 if reading.get("unreadable") else 3), question
    scores = score.pack_scores(["a", "b"], ["b", "c", "d"], 100, 200)
    assert scores == {"expected found": 1, "share found": 1 / 3, "first found": True,
                      "within budget": True}  # fmt: skip
    assert not score.pack_scores(["c"], ["b", "c"], 300, 200)["first found"]
    assert not score.pack_scores(["c"], ["b", "c"], 300, 200)["within budget"]
