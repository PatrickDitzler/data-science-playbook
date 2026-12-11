"""The feedback context experiment, stage 1: the invented world, the readers, and the store."""

import hashlib
import inspect
import json
import shutil
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from dskit.feedback import readers, store, synth

N_ITEMS = 120
#: what the audit hook records while LISTEN is not empty; a hook cannot be removed once added
OPENED: list = []
LISTEN: list = []


def fingerprint(folder):
    """Return a hash of every file's name and bytes under ``folder``."""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(path.relative_to(folder).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("world")
    made = synth.generate(folder, N_ITEMS, seed=7)
    labels = [
        json.loads(line)
        for line in (made["truth"] / "labels.jsonl").read_text("utf-8").splitlines()
    ]
    return made, labels


def test_the_same_seed_gives_the_same_world(tmp_path, world):
    made, _ = world
    again = synth.generate(tmp_path / "again", N_ITEMS, seed=7)
    other = synth.generate(tmp_path / "other", N_ITEMS, seed=8)
    assert fingerprint(again["exports"]) == fingerprint(made["exports"])
    assert fingerprint(again["truth"]) == fingerprint(made["truth"])
    assert fingerprint(other["exports"]) != fingerprint(made["exports"])


def test_generate_refuses_a_used_folder_and_too_few_items(tmp_path, world):
    made, _ = world
    with pytest.raises(FileExistsError):
        synth.generate(made["exports"].parent, N_ITEMS)
    with pytest.raises(ValueError, match="at least"):
        synth.generate(tmp_path / "tiny", 3)


def test_every_item_has_a_label_and_the_taxonomy_is_three_levels(world):
    made, labels = world
    # a chat reply posted outside its thread is an item of its own, so there can be a few more
    assert len(labels) == made["items"] == sum(made["by_tool"].values())
    assert N_ITEMS <= made["items"] <= N_ITEMS * 1.05
    assert all(label["depth"] in (1, 2, 3) for label in labels if label["path"])
    known = {(s["theme"], s["category"], s["subcategory"]) for s in synth.taxonomy()}
    paths = [tuple(label["path"]) for label in labels if label["path"]]
    assert paths and set(paths) <= known
    assert len({sub for _, _, sub in known}) == len(known)  # subcategory names are unique


def test_every_reader_round_trips_its_export(world):
    made, labels = world
    documents, segments = readers.read_all(made["exports"])
    by_tool = {}
    for doc in documents:
        by_tool[doc["source_tool"]] = by_tool.get(doc["source_tool"], 0) + 1
    assert by_tool == made["by_tool"]
    assert {doc["id"] for doc in documents} == {label["id"] for label in labels}
    text_of = {}
    for segment in segments:
        text_of.setdefault(segment["document_id"], []).append(segment["raw_text"])
    for label in labels:  # every planted signal sentence is found in its own document
        joined = "\n".join(text_of.get(label["id"], []))
        assert all(sentence in joined for sentence in label["signal"]), label["id"]
    for doc in documents:
        positions = [s["position"] for s in segments if s["document_id"] == doc["id"]]
        assert positions == list(range(len(positions)))


def test_readers_never_see_the_truth(tmp_path, world):
    made, _ = world
    copy = tmp_path / "exports"
    shutil.copytree(made["exports"], copy)  # the truth folder is left behind
    assert readers.read_all(copy) == readers.read_all(made["exports"])
    assert "truth" not in inspect.getsource(readers).lower()
    assert "synth" not in inspect.getsource(readers)  # it cannot rebuild the world either
    sys.addaudithook(
        lambda event, args: OPENED.append(args[0]) if event == "open" and LISTEN else None
    )
    LISTEN.append(True)
    try:
        readers.read_all(made["exports"])
    finally:
        opened, OPENED[:] = list(OPENED), []
        LISTEN.clear()
    paths = [Path(str(path)) for path in opened if isinstance(path, (str, Path))]
    assert any(made["exports"] in path.parents for path in paths)  # the hook saw the reads
    assert not any(made["truth"] in path.parents or path == made["truth"] for path in paths)


def test_duplicates_follow_their_originals_and_nothing_is_after_the_export(world):
    made, labels = world
    documents, _ = readers.read_all(made["exports"])
    created = {doc["id"]: doc["created_at"] for doc in documents}
    for label in labels:
        if label["duplicate_of"]:
            assert created[label["duplicate_of"]] < created[label["id"]], label["id"]
    end = (synth.START + timedelta(days=synth.DAYS)).isoformat()
    tickets = [doc for doc in documents if doc["source_tool"] == "helpdesk"]
    assert all((doc["fields"]["solved_at"] or "") < end for doc in tickets)
    board = json.loads((made["exports"] / "board" / "posts.json").read_text("utf-8"))["posts"]
    assert all(c["created_at"] < end for post in board for c in post["comments"])


def test_store_counts_match_the_generator(tmp_path, world):
    made, _ = world
    documents, segments = readers.read_all(made["exports"])
    path = store.load(tmp_path / "store.sqlite", documents, segments)
    assert store.schema_version(path) == store.SCHEMA_VERSION
    counts = store.query(path, "SELECT source_tool, COUNT(*) AS n FROM documents GROUP BY 1")
    assert dict(zip(counts["source_tool"], counts["n"], strict=True)) == made["by_tool"]
    assert store.query(path, "SELECT COUNT(*) AS n FROM segments")["n"][0] == len(segments)
    first = store.query(path, "SELECT fields FROM documents WHERE id = ?", [documents[0]["id"]])
    assert json.loads(first["fields"][0]) == documents[0]["fields"]
    store.load(path, documents[:1], [])  # loading again replaces the file
    assert store.query(path, "SELECT COUNT(*) AS n FROM documents")["n"][0] == 1
