"""Tests for the tagging channels, the roll-up, the cascade, and their scores."""

import sqlite3
from contextlib import closing

import pandas as pd
import pytest

from dskit.feedback import clean, readers, score, store, synth, tag


@pytest.fixture(scope="module")
def taxonomy(tmp_path_factory):
    return tag.load_taxonomy(tag.write_taxonomy(tmp_path_factory.mktemp("tax") / "taxonomy.csv"))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("world")
    made = synth.generate(folder, 400, seed=3)
    documents, segments = readers.read_all(made["exports"])
    path = store.load(folder / "store.sqlite", documents, segments)
    found = clean.passages(documents, segments, "rules")
    store.add_passages(path, found)
    return documents, found, score.read_truth(made["truth"]), path


def test_the_taxonomy_file_defines_every_node(taxonomy, tmp_path):
    table = taxonomy.table
    assert (
        table["level"].value_counts()[["theme", "category", "subcategory"]] == [7, 18, 54]
    ).all()
    assert (table["definition"] != "").all()
    for row in synth.taxonomy():
        assert taxonomy.path(row["subcategory"]) == (row["theme"], row["category"],
                                                     row["subcategory"])  # fmt: skip
    flat = taxonomy.flat()
    assert ((flat["theme"] == tag.OTHER) & (flat["subcategory"] == tag.OTHER)).sum() == 1
    again = tag.load_taxonomy(tag.write_taxonomy(tmp_path / "again.csv"))
    assert again.version == taxonomy.version  # the same file gives the same version


def _passage(pid, item, text="text"):
    return {"id": pid, "document_id": item, "text": text}


def _row(pid, path, confidence, cost=0.0):
    return tag._tag(pid, path, confidence, cost=cost, seconds=0.5)


def test_roll_up_cuts_at_the_confident_depth_and_keeps_two_extras(taxonomy):
    a = taxonomy.path("card drag")
    b = taxonomy.path("timeline zoom")
    c = taxonomy.path("invoice details")
    d = taxonomy.path("webhooks")
    passages = [_passage(f"p{i}", "one") for i in range(6)]
    passages += [_passage("q", "two"), _passage("r", "four")]
    tags = pd.DataFrame([
        _row("p0", a, [0.9, 0.8, 0.3]),
        _row("p1", a, [0.8, 0.7, 0.6]),  # agrees with p0, so a wins
        _row("p2", b, [0.9, 0.9, 0.9]),
        _row("p3", c, [0.7, 0.7, 0.7]),
        _row("p4", d, [0.6, 0.6, 0.2]),  # a third extra, and under the threshold anyway
        _row("p5", ("other",), [0.99]),
        _row("q", ("other",), [0.9]),
        _row("r", (), []),  # a chat answer in the wrong format
    ])  # fmt: skip
    items = tag.roll_up(passages, tags, ["one", "two", "three", "four"],
                        {"category": 0.5, "subcategory": 0.65, "second": 0.5})  # fmt: skip
    one = items[items["target_id"] == "one"]
    assert list(one["rank"]) == [0, 1, 2]
    assert tuple(one.iloc[0][["theme", "category"]]) == a[:2]
    assert pd.isna(one.iloc[0]["subcategory"])  # best subcategory confidence 0.6 < 0.65
    assert one.iloc[0]["certainty"] == 0.6
    assert list(one["subcategory"].iloc[1:]) == [b[2], c[2]]
    assert one["cost"].iloc[0] == 0.0 and one["seconds"].iloc[0] == 3.0
    for item in ("two", "three"):  # only "other", or no passages at all
        assert items.loc[items["target_id"] == item, "theme"].tolist() == [tag.OTHER]
    assert items.loc[items["target_id"] == "four", "theme"].isna().all()  # no path at all
    certainty = items[items["rank"] == 0].set_index("target_id")["certainty"].to_dict()
    assert certainty == {"one": 0.6, "two": 0.9, "three": 1.0, "four": 0.0}
    assert one["cost"].iloc[1:].isna().all()  # an item's cost sits on its main row only


def test_scores_credit_a_vague_path_and_count_an_overreach():
    truth = {
        "a": {"path": ["T", "C", "S"], "depth": 2, "second_path": None},
        "b": {"path": ["T", "C", "S"], "depth": 2, "second_path": None},
        "c": {"path": ["T", "C", "S"], "depth": 3, "second_path": ["T", "D", "R"]},
        "d": {"path": None, "depth": None, "second_path": None},
    }
    items = pd.DataFrame([
        {"target_id": "a", "rank": 0, "theme": "T", "category": "C", "subcategory": None},
        {"target_id": "b", "rank": 0, "theme": "T", "category": "C", "subcategory": "S"},
        {"target_id": "c", "rank": 0, "theme": "T", "category": "C", "subcategory": "S"},
        {"target_id": "c", "rank": 1, "theme": "T", "category": "D", "subcategory": "R"},
        {"target_id": "d", "rank": 0, "theme": "other", "category": None, "subcategory": None},
    ])  # fmt: skip
    found = score.tagging(items, truth, ["a", "b", "c", "d"])
    assert found["path"] == 0.75  # b went past its depth
    assert found["overreach"] == 0.5
    assert found["subcategory"] == 1.0 and found["second issue found"] == 1.0
    base = score.majority(truth, ["a", "b", "c"], ["a", "b", "c", "d"])
    assert base["guess"] == "T > C" and base["path"] == 0.5


def test_the_ngram_channel_runs_resumes_and_keeps_every_run(world, taxonomy):
    documents, found, truth, path = world
    split = score.split_items(documents, seed=1)
    assert split == score.split_items(documents, seed=1)
    train = {item for item, name in split.items() if name == "train"}
    rows = score.passage_paths(found, truth, train)
    assert all(truth[item]["second_path"] is None for _, _, item in rows)
    channel = tag.NgramChannel().fit(*zip(*rows, strict=True))
    test = [p for p in found if split[p["document_id"]] == "test"]
    run_id, tags, new = tag.run(path, channel, test, taxonomy, "rules")
    assert new == len(test) == len(tags)
    for row in tags.itertuples():
        said = [v for v in (row.theme, row.category, row.subcategory) if v]
        assert said[0] in taxonomy.children("theme")
        if len(said) == 3:
            assert taxonomy.path(said[2]) == tuple(said)
        assert 0 <= row.confidence_theme <= 1
    again, _, new = tag.run(path, channel, test, taxonomy, "rules")
    assert (again, new) == (run_id, 0)  # the same settings resume
    fewer = tag.NgramChannel().fit(*zip(*rows[:200], strict=True))
    other, _, new = tag.run(path, fewer, test[:5], taxonomy, "rules")
    assert other != run_id and new == 5
    counts = store.query(path, "SELECT run_id, COUNT(*) AS n FROM tags GROUP BY run_id")
    assert dict(zip(counts["run_id"], counts["n"], strict=True)) == {run_id: len(test), other: 5}
    items = tag.roll_up(test, tags, sorted({p["document_id"] for p in test}),
                        {"category": 0.2, "subcategory": 0.2, "second": 0.5})  # fmt: skip
    kept = tag.save_roll_up(path, run_id, items, {"category": 0.2}, taxonomy, "rules")
    assert len(store.read_tags(path, kept, "item")) == len(items)
    assert store.schema_version(path) == store.SCHEMA_VERSION == 4


def test_an_older_store_gets_the_tagging_tables(world, tmp_path):
    documents, _, _, _ = world
    path = store.load(tmp_path / "old.sqlite", documents[:5], [])
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executescript("DROP TABLE tags; DROP TABLE runs;")
        connection.execute("PRAGMA user_version = 2")
    run_id, resumed = store.start_run(path, "c", "m", "v", "rules", {"a": 1})
    assert (resumed, store.schema_version(path)) == (False, 4)
    assert store.start_run(path, "c", "m", "v", "rules", {"a": 1}) == (run_id, True)


def test_the_chat_channel_reads_answers_and_counts_format_failures(taxonomy):
    answers = iter(["Theme: Planning\nSubcategory: card drag\nQuote: x",
                    "Theme: other\nSubcategory: other",
                    "I am not sure."])  # fmt: skip
    channel = tag.ChatChannel("fake", ask=lambda prompts: [next(answers) for _ in prompts])
    assert channel.missing() is None
    rows = channel.tag([_passage(f"p{i}", "x") for i in range(3)], taxonomy)
    assert [(r["theme"], r["category"], r["subcategory"]) for r in rows] == [
        taxonomy.path("card drag"), (tag.OTHER, None, None), (None, None, None)]  # fmt: skip


def test_the_hosted_and_decisions_channels_say_why_they_cannot_run(monkeypatch):
    for name in ("DSKIT_LLM_BASE_URL", "DSKIT_LLM_MODEL", "DSKIT_DECISIONS_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert "DSKIT_LLM_BASE_URL" in tag.ChatChannel(hosted=True).missing()
    assert "DSKIT_DECISIONS_API_KEY" in tag.DecisionsChannel().missing()


def test_the_decisions_channel_asks_one_level_at_a_time(taxonomy):
    asked = []

    def decide(text, question, options, **found):
        asked.append(set(options))
        choice = {0: "Planning", 1: "Boards", 2: "card drag"}[len(asked) - 1]
        return {"choice": choice, "probabilities": {choice: 0.8}, "cost": 0.001,
                "input_tokens": 10, "failure": None}  # fmt: skip

    rows = tag.DecisionsChannel(decide=decide).tag([_passage("p", "x")], taxonomy)
    assert asked[1] == set(taxonomy.children("category", "Planning"))
    assert asked[2] == set(taxonomy.children("subcategory", "Boards"))
    assert (rows[0]["subcategory"], rows[0]["confidence_category"]) == ("card drag", 0.8)
    assert rows[0]["cost"] == pytest.approx(0.003)


def test_the_cascade_sends_only_unsure_items():
    cheap = pd.DataFrame([
        {"target_id": "a", "rank": 0, "theme": "T", "certainty": 0.9},
        {"target_id": "b", "rank": 0, "theme": "T", "certainty": 0.2},
        {"target_id": "c", "rank": 0, "theme": "T", "certainty": 0.1},
    ])  # fmt: skip
    costly = pd.DataFrame([{"target_id": "b", "rank": 0, "theme": "U", "certainty": None}])
    mixed = tag.cascade(cheap, costly, 0.5).set_index("target_id")
    assert mixed["escalated"].to_dict() == {"a": False, "b": True, "c": False}
    assert mixed.loc["b", "theme"] == "U"  # c is unsure, but the costly channel never saw it
