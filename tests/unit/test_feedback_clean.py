"""The feedback context experiment, stage 2: cleaning, passages, marking, and scoring."""

import inspect
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from dskit.feedback import clean, readers, score, signal, store, synth

N_ITEMS = 400
#: what the audit hook records while LISTEN is not empty; a hook cannot be removed once added
OPENED: list = []
LISTEN: list = []


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    made = synth.generate(tmp_path_factory.mktemp("world"), N_ITEMS, seed=11)
    documents, segments = readers.read_all(made["exports"])
    return made, documents, segments


@pytest.fixture(scope="module")
def cleaned(world):
    _, documents, segments = world
    return {channel: clean.passages(documents, segments, channel) for channel in clean.CHANNELS}


def test_each_rule_drops_only_its_own_kind_of_text():
    email = (
        "Hi there,\n\nThe export fails every night.\n\nThanks,\nAda Example\nSome Company\n"
        "Phone: 555-0100\n\nCONFIDENTIALITY NOTICE: for the named recipient only."
    )
    text = clean.drop_greeting(clean.drop_signature(clean.drop_legal_footer(email)))
    assert text == "The export fails every night."
    quoted = "Still broken.\n\nOn 2026-01-02, Support wrote:\n> Try again."
    assert clean.drop_quoted_reply(quoted) == "Still broken."
    assert clean.drop_auto_reply("I am out of the office until Monday.") == ""
    assert clean.drop_placeholder("n/a") == ""
    assert clean.drop_placeholder("No dark mode.") == "No dark mode."
    # a greeting word that opens a one-line message goes, and the message stays
    assert clean.drop_greeting("hello The member count is wrong.") == "The member count is wrong."
    assert clean.drop_greeting("Hello The member count is wrong.") == "The member count is wrong."


def test_passages_are_short_numbered_and_point_at_real_segments(world, cleaned):
    *_, segments = world
    positions = {(s["document_id"], s["position"]) for s in segments}
    for channel, found in cleaned.items():
        assert len({p["id"] for p in found}) == len(found)
        assert {p["channel"] for p in found} == {channel}
        for passage in found:
            assert (passage["document_id"], passage["first_segment"]) in positions
            assert (passage["document_id"], passage["last_segment"]) in positions
            assert passage["text"].strip()
            if len(clean.sentences(passage["text"])) > 1:
                assert passage["tokens"] <= clean.MAX_TOKENS
        by_doc: dict = {}
        for passage in found:
            by_doc.setdefault(passage["document_id"], []).append(passage["position"])
        assert all(numbers == list(range(len(numbers))) for numbers in by_doc.values())
    # the full rules keep fewer tokens than the layout rules alone
    tokens = {channel: sum(p["tokens"] for p in found) for channel, found in cleaned.items()}
    assert tokens["rules"] < tokens["layout rules"]


def test_cleaning_and_marking_never_see_the_truth(world):
    made, documents, segments = world
    for module in (clean, signal):
        source = inspect.getsource(module)
        assert "truth" not in source.split('"""', 2)[2].lower(), module.__name__
        assert "import score" not in source and "synth" not in source, module.__name__
    sys.addaudithook(
        lambda event, args: OPENED.append(args[0]) if event == "open" and LISTEN else None
    )
    LISTEN.append(True)
    try:
        documents, segments = readers.read_all(made["exports"])
        for channel in clean.CHANNELS:
            clean.passages(documents, segments, channel)
    finally:
        opened, OPENED[:] = list(OPENED), []
        LISTEN.clear()
    paths = [Path(str(path)) for path in opened if isinstance(path, (str, Path))]
    assert any(made["exports"] in path.parents for path in paths)  # the hook saw the reads
    assert not any(made["truth"] in path.parents or path == made["truth"] for path in paths)


def test_cleaning_removes_noise_and_keeps_signal(world, cleaned):
    made, documents, segments = world
    truth = score.read_truth(made["truth"])
    table = score.cleaning(documents, segments, cleaned["rules"], truth)
    lighter = score.cleaning(documents, segments, cleaned["layout rules"], truth)
    totals = table[["noise pieces", "noise removed", "signal sentences", "signal kept"]].sum()
    # the invented text is hard on purpose, so these bounds are loose
    assert totals["signal kept"] / totals["signal sentences"] > 0.75
    assert totals["noise removed"] / totals["noise pieces"] > 0.5
    assert table["noise removed"].sum() > lighter["noise removed"].sum()
    assert (table["tokens after"] <= table["tokens before"]).all()


def test_the_store_adds_passages_and_marks_and_leaves_raw_text_alone(tmp_path, world, cleaned):
    _, documents, segments = world
    path = tmp_path / "store.sqlite"
    store.load(path, documents, segments)
    with closing(sqlite3.connect(path)) as connection, connection:  # make it a version 1 file
        connection.executescript("DROP TABLE signal_marks; DROP TABLE passages;")
        connection.execute("PRAGMA user_version = 1")
    raw = store.query(path, "SELECT * FROM segments ORDER BY id")
    for found in cleaned.values():
        store.add_passages(path, found)
    assert store.schema_version(path) == store.SCHEMA_VERSION == 2
    assert store.query(path, "SELECT * FROM segments ORDER BY id").equals(raw)
    counts = store.query(path, "SELECT channel, COUNT(*) AS n FROM passages GROUP BY 1")
    assert dict(zip(counts["channel"], counts["n"], strict=True)) == {
        channel: len(found) for channel, found in cleaned.items()
    }
    found = cleaned["rules"]
    store.add_marks(path, "cue rules", "1", {p["id"]: 1.0 for p in found})
    store.add_passages(path, found)  # running a channel again replaces its passages
    left = store.query(path, "SELECT COUNT(*) AS n FROM signal_marks")["n"][0]
    total = store.query(path, "SELECT COUNT(*) AS n FROM passages")["n"][0]
    assert left == 0  # their old marks go with them
    assert total == sum(len(f) for f in cleaned.values())
    newer = [{**p, "channel_version": "2"} for p in found]
    clean._number(newer)  # a new version of a channel sits next to the old one
    store.add_passages(path, newer)
    total = store.query(path, "SELECT COUNT(*) AS n FROM passages")["n"][0]
    assert total == sum(len(f) for f in cleaned.values()) + len(found)


def test_markers_score_every_passage_and_the_model_learns(world, cleaned):
    made, documents, _ = world
    truth = score.read_truth(made["truth"])
    found = cleaned["layout rules"]
    texts, true = [p["text"] for p in found], score.labels(found, truth)
    assert 0 < true.mean() < 1
    assert signal.cue_kinds("Please add dark mode, the export is broken.") == [
        "problem",
        "request",
    ]
    rules = signal.rule_scores(texts)
    assert set(np.unique(rules)) <= {0.0, 1.0}
    labeled = score.train_documents(documents, share=0.5, seed=1)
    train = np.array([p["document_id"] in labeled for p in found])
    model = signal.TfidfMarker(folds=3).fit(
        [t for t, keep in zip(texts, train, strict=True) if keep],
        true[train],
        [p["document_id"] for p, keep in zip(found, train, strict=True) if keep],
    )
    held = {doc["id"] for doc in documents} - labeled
    sources = {doc["id"]: doc["source_type"] for doc in documents}
    table = score.marking(found, true, {"model": model.scores(texts)}, held, sources)
    assert table.loc[("all", "model"), "recall"] > 0.8
    assert table.loc[("all", "model"), "precision"] > 0.8
