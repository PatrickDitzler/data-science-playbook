"""Tests for the discovered taxonomy, flags, proposals, and the browsing store."""

import json

import pandas as pd
import pytest

from dskit.feedback import browse, clean, flags, readers, score, signal, store, synth, taxonomy


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    folder = tmp_path_factory.mktemp("world")
    made = synth.generate(folder, 600, seed=5)
    documents, segments = readers.read_all(made["exports"])
    found = clean.passages(documents, segments, "rules")
    marks = signal.rule_scores([p["text"] for p in found])
    marked = [p for p, mark in zip(found, marks, strict=True) if mark >= 0.5]
    return documents, segments, found, marked, score.read_truth(made["truth"])


@pytest.fixture
def saved(world, tmp_path):
    documents, segments, found, marked, _ = world
    path = store.load(tmp_path / "store.sqlite", documents, segments)
    store.add_passages(path, found)
    tree = taxonomy.discover(marked, seed=1)
    taxonomy.save(path, tree)
    return path, tree


def test_sizes_follow_a_fixed_rule():
    assert taxonomy.sizes_for(8_000) == (7, 21, 63)
    assert taxonomy.sizes_for(10) == (2, 3, 6)


def test_discover_finds_a_nested_tree_with_an_other_node(world):
    _, _, _, marked, _ = world
    tree = taxonomy.discover(marked, seed=1)
    nodes = tree.nodes.set_index("node_id")
    assert set(nodes["level"]) == {"theme", "category", "subcategory"}
    for row in tree.assignment.dropna(subset=["subcategory"]).itertuples():
        assert nodes.at[row.subcategory, "parent_id"] == row.category
        assert nodes.at[row.category, "parent_id"] == row.theme
        assert tree.path_of(row.subcategory) == (row.theme, row.category, row.subcategory)
    other = tree.assignment["theme"].isna()
    assert 0.05 < other.mean() < 0.2  # about a tenth goes to "other"
    assert {p for p, path in tree.paths().items() if path == (taxonomy.OTHER,)} == set(
        tree.assignment.loc[other, "passage_id"]
    )
    assert (nodes["name"] != "").all() and (nodes["name_source"] == "top terms").all()
    flat = tree.for_tagging().flat()
    assert len(flat) == (nodes["level"] == "subcategory").sum() + 1  # every fine node, and other


def test_a_namer_can_name_the_nodes(world):
    _, _, _, marked, _ = world
    tree = taxonomy.discover(marked, seed=1, namer=lambda terms, examples: terms[0].upper())
    assert (tree.nodes["name_source"] == "namer").all()
    assert tree.nodes["name"].str.isupper().all()


def test_node_ids_survive_a_rerun(world):
    _, _, _, marked, _ = world
    first = taxonomy.discover(marked, seed=1)
    again = taxonomy.discover(marked, seed=1, previous=first, version="v2")
    assert set(again.nodes["node_id"]) == set(first.nodes["node_id"])
    assert {row["kind"] for row in again.lineage} == {"same"}
    other = taxonomy.discover(marked[: len(marked) // 2], seed=1, previous=first, version="v3")
    kinds = {row["kind"] for row in other.lineage}
    assert "new" in kinds or "dropped" in kinds  # half the data changes some nodes
    assert set(other.nodes["node_id"]) & set(first.nodes["node_id"])


def test_a_version_is_stored_and_read_back(world, saved):
    _, _, found, _, _ = world
    path, tree = saved
    assert store.schema_version(path) == 4
    back = taxonomy.load(path, tree.version, found)
    assert back.paths() == tree.paths()
    assert len(back.nodes) == len(tree.nodes)
    versions = taxonomy.versions(path)
    assert list(versions["version"]) == ["v1"] and versions["nodes"][0] == len(tree.nodes)
    proposals = store.query(path, "SELECT kind FROM proposals")
    assert set(proposals["kind"]) <= {"new node from other"}
    with pytest.raises(ValueError):
        store.insert(path, "documents", [{"id": "x"}])


def test_a_correction_wins_and_becomes_weighted_training(world, saved):
    _, _, found, _, _ = world
    path, tree = saved
    fine = sorted(tree.nodes[tree.nodes["level"] == "subcategory"]["node_id"])
    item = next(
        p["document_id"] for p in found if tree.paths().get(p["id"], ("other",))[0] != "other"
    )
    flags.flag(path, item, "v1", fine[0], fine[1], who="a")
    flags.flag(path, item, "v1", fine[1], fine[2], who="b")  # the latest correction wins
    flags.flag(path, found[0]["document_id"], "v1", None, None, new_name="a new thing")
    assert flags.corrections(path, "v1") == {item: fine[2]}
    fixed = {item: tree.path_of(fine[2])}
    _, labels, items, weights = flags.training_rows(found, tree.paths(), fixed)
    mine = [i for i, name in enumerate(items) if name == item and weights[i] > 1]
    assert mine and all(labels[i] == fixed[item] for i in mine)
    assert all(weights[i] == flags.CORRECTION_WEIGHT for i in mine)
    tags = pd.DataFrame([{"target_id": item, "rank": 0, "theme": "x", "category": None,
                          "subcategory": None}])  # fmt: skip
    assert (
        tuple(flags.win(tags, fixed).iloc[0][["theme", "category", "subcategory"]]) == fixed[item]
    )
    read = flags.read(path)
    assert list(read["who"]) == ["a", "b", "someone"] and read["created_at"].notna().all()


def test_similar_items_are_queued(world, saved):
    _, _, found, _, _ = world
    path, _ = saved
    items, vectors = flags.item_vectors(found)
    flag_id = flags.flag(path, items[0], "v1", None)
    queued = flags.queue_similar(path, flag_id, items[0], items, vectors, k=5)
    assert len(queued) == 5 and items[0] not in queued
    assert set(flags.pending(path)) == set(queued)
    flags.done(path, queued[:2])
    assert set(flags.pending(path)) == set(queued[2:])


def test_repeated_flags_propose_changes_applied_as_a_new_version(world, saved):
    _, _, found, _, _ = world
    path, tree = saved
    fine = sorted(tree.nodes[tree.nodes["level"] == "subcategory"]["node_id"])
    sizes = tree.assignment["subcategory"].value_counts()
    big = [n for n in fine if sizes.get(n, 0) >= 8]
    merging, splitting, target = big[0], big[1], big[2]
    items = sorted({p["document_id"] for p in found})
    for i in range(3):
        flags.flag(path, items[i], "v1", merging, target)
        flags.flag(path, items[10 + i], "v1", splitting, fine[i])
        flags.flag(path, items[20 + i], "v1", fine[-1], None, new_name="offline mode")
    pending = flags.propose(path, "v1", min_flags=3)
    kinds = {json.loads(row.nodes).get("node") or json.loads(row.nodes)["name"]: row.kind
             for row in pending.itertuples()}  # fmt: skip
    assert kinds[merging] == "merge" and kinds[splitting] == "split"
    assert kinds["offline mode"] == "new node"
    assert len(flags.propose(path, "v1", min_flags=3)) == len(pending)  # not proposed twice
    chosen = [int(row.id) for row in pending.itertuples() if row.kind != "new node from other"]
    new = flags.apply_proposals(path, chosen, tree, found, "v2")
    assert new.parent == "v1" and merging not in set(new.nodes["node_id"])
    assert splitting not in set(new.nodes["node_id"])
    assert set(tree.nodes["node_id"]) - {merging, splitting} <= set(new.nodes["node_id"])
    assert taxonomy.load(path, "v1", found).paths() == tree.paths()  # v1 is unchanged
    lineage = store.query(path, "SELECT kind, COUNT(*) AS n FROM node_lineage "
                          "WHERE to_version = 'v2' GROUP BY kind")  # fmt: skip
    counts = dict(zip(lineage["kind"], lineage["n"], strict=True))
    assert counts["merged"] == 1 and counts["split"] == 2 and counts["new"] == 1
    added = new.nodes[new.nodes["name_source"] == "flag"]
    assert list(added["name"]) == ["offline mode"]
    fixed = flags.corrections(path, "v2", new)
    assert fixed[items[0]] == target  # mapped forward
    assert fixed[items[20]] == added["node_id"].iloc[0]  # a new node's flags now count
    assert flags.forward(path, merging, "v1", "v2") == target
    applied = store.query(path, "SELECT status, applied_version FROM proposals WHERE id IN "
                          f"({', '.join(map(str, chosen))})")  # fmt: skip
    assert set(applied["applied_version"]) == {"v2"}


def test_the_scorer_rewards_a_perfect_tree(world):
    _, _, found, _, truth = world
    known = score.passage_truth(found, truth)
    perfect = pd.DataFrame({
        "passage_id": list(known),
        "document_id": [None] * len(known),
        **{level: [path[depth] if len(path) > depth else None for path in known.values()]
           for depth, level in enumerate(("theme", "category", "subcategory"))},
    })  # fmt: skip
    match = score.discovery(perfect, found, truth)
    assert (match["purity"] == 1.0).all() and (match["adjusted Rand index"] == 1.0).all()
    assert score.agreement(perfect, perfect) == {"theme": 1.0, "category": 1.0, "subcategory": 1.0}


def test_simulated_flags_use_the_truth(world):
    _, _, found, marked, truth = world
    tree = taxonomy.discover(marked, seed=1)
    items = sorted(truth)
    meaning = score.node_meaning(tree.assignment, found, truth, items)
    home = score.homes(tree.assignment, found, truth, items)
    wrong = pd.DataFrame([{"target_id": item, "rank": 0, "theme": None, "category": None,
                           "subcategory": None} for item in items])  # fmt: skip
    made = score.simulate_flags(wrong, truth, meaning, home, items, 50, wrong_share=0.0)
    assert len(made) == 50
    for one in made:
        true = score.true_path(truth[one["item_id"]])
        assert len(true) == 3
        assert one["correct"] == home.get(true[2]) and (one["new_name"] is None) == (
            true[2] in home
        )


def test_the_browsing_store(tmp_path):
    path = browse.small_world(tmp_path, n_items=120, seed=2)
    assert browse.small_world(tmp_path, n_items=120, seed=2) == path  # built once
    version = browse.latest_version(path)
    shown = browse.items(path, version)
    assert len(shown) and {"source_tool", "link", "text", "node", "name"} <= set(shown.columns)
    nodes = browse.nodes(path, version)
    fine = nodes[nodes["level"] == "subcategory"].index[0]
    item = shown.index[0]
    flags.flag(path, item, version, shown.at[item, "node"], fine)
    again = browse.items(path, version)
    assert again.at[item, "node"] == fine and again.at[item, "corrected"]


def test_a_merge_into_a_node_split_later_maps_to_a_live_node(world, saved):
    _, _, found, _, _ = world
    path, tree = saved
    sizes = tree.assignment["subcategory"].value_counts()
    big = sorted(n for n in sizes.index if sizes[n] >= 8)
    source, target = big[0], big[1]
    item = sorted({p["document_id"] for p in found})[30]
    flags.flag(path, item, "v1", None, source)
    merge, split = store.insert(path, "proposals", [
        {"taxonomy_version": "v1", "kind": "merge", "nodes": json.dumps({"node": source,
         "into": target}), "reason": "test", "created_at": store.now()},
        {"taxonomy_version": "v1", "kind": "split", "nodes": json.dumps({"node": target}),
         "reason": "test", "created_at": store.now()}])  # fmt: skip
    new = flags.apply_proposals(path, [merge, split], tree, found, "v2")
    assert new.nodes["node_id"].is_unique
    mapped = flags.corrections(path, "v2", new)[item]
    assert mapped in set(new.nodes["node_id"]) and len(new.path_of(mapped)) == 3
    assert taxonomy.versions(path)["note"].iloc[-1] == "1 merge, 1 split"
    sibling = flags.apply_proposals(path, [split], tree, found, "v3")  # v3 from v1, apart
    made = set(sibling.nodes["node_id"]) - set(tree.nodes["node_id"])
    assert not made & (set(new.nodes["node_id"]) - set(tree.nodes["node_id"]))  # no id reused
    first = store.query(path, "SELECT applied_version FROM proposals WHERE id = ?", (split,))
    assert first["applied_version"][0] == "v2"  # applying again keeps the first record
