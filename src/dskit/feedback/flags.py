"""Let people flag a wrong tag, and let the flags correct the tags and the taxonomy.

Part of the feedback context experiment, a work in progress: the rules and tables may
change without notice, and every result comes from invented data.

A flag says an item's tag is wrong. It may name the right node, or propose a new one.
It is stored with who made it, when, the taxonomy version, and the node it disputes.
The rules:

* the latest flag with a correction wins for its item, in every later run and in every
  later version made from its own: :func:`corrections` maps it forward when a node is
  merged or split, and drops it only if its node is dropped;
* corrections become training examples for the cheap channel, weighted above the
  cluster labels (:func:`training_rows`);
* the items most like a flagged one are queued to be tagged again (:func:`queue_similar`);
* a node that collects repeated flags is proposed for a merge or a split
  (:func:`propose`), and :func:`apply_proposals` makes a new taxonomy version, never a
  change in place.
"""

from __future__ import annotations

import json
import warnings
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics.pairwise import cosine_similarity

from dskit.feedback import store, taxonomy
from dskit.nlp import themes

#: how much a person's correction counts against one cluster label, in training
CORRECTION_WEIGHT = 5.0


def flag(
    store_path: str | Path,
    item_id: str,
    version: str,
    disputed: str | None,
    correct: str | None = None,
    new_name: str | None = None,
    who: str = "someone",
    source: str = "person",
) -> int:
    """Store one flag and return its id. ``correct`` is a node id in ``version``."""
    return store.insert(store_path, "flags", [{
        "item_id": item_id, "taxonomy_version": version, "disputed_node": disputed,
        "correct_node": correct, "new_node_name": new_name, "who": who, "source": source,
        "created_at": store.now()}])[0]  # fmt: skip


def read(store_path: str | Path) -> pd.DataFrame:
    """Return every flag, oldest first."""
    return store.query(store_path, "SELECT * FROM flags ORDER BY id")


def _chain(store_path, start: str, end: str) -> list[str] | None:
    """Return the versions from ``start`` to ``end`` along parent links, or None."""
    parents = dict(store.query(store_path, "SELECT version, parent FROM taxonomy_versions")
                   .itertuples(index=False, name=None))  # fmt: skip
    chain = [end]
    while chain[0] != start:
        before = parents.get(chain[0])
        if before is None:
            return None
        chain.insert(0, before)
    return chain


def _step(lineage: pd.DataFrame, sizes: dict, node: str, after: str) -> str | None:
    """Return what ``node`` became in version ``after``: itself if it is still there, the
    node it was merged into, or the larger part it was split into; None if dropped."""
    for _ in range(len(lineage) + 1):  # follow a merge into a node that later changed
        if node in sizes:
            return node
        rows = lineage[(lineage["to_version"] == after) & (lineage["from_node"] == node)]
        parts = [n for n in rows["to_node"] if isinstance(n, str)]
        if not parts:
            return None
        node = max(sorted(parts), key=lambda n: sizes.get(n, -1))
    return None


def forward(store_path: str | Path, node: str, start: str, end: str) -> str | None:
    """Return the node in version ``end`` that ``node`` of version ``start`` became.

    A merged node becomes the node it joined. A split node becomes its larger part,
    unless :func:`corrections` finds the item's own passages in the other part. A
    dropped node, or an ``end`` not made from ``start``, gives None.
    """
    chain = _chain(store_path, start, end)
    if chain is None:
        return None
    lineage = store.query(store_path, "SELECT * FROM node_lineage")
    for after in chain[1:]:
        sizes = dict(store.query(store_path, "SELECT node_id, size FROM taxonomy_nodes WHERE "
                                 "version = ?", (after,)).itertuples(index=False, name=None))  # fmt: skip
        node = _step(lineage, sizes, node, after)
        if node is None:
            return None
    return node


def corrections(
    store_path: str | Path, version: str, found: taxonomy.Discovered | None = None
) -> dict[str, str]:
    """Return the corrected fine node of every flagged item, in ``version``.

    The latest flag with a correction decides for its item, in this version and every
    later one made from it. A flag that asked for a new node counts once a version
    holds a node of that name made from flags. If the latest correction's node was
    dropped on the way, the item has no correction rather than an older one. When the
    corrected node was split on the way, the part that holds most of the item's
    passages is used if ``found`` (this version's passages and nodes) is given, and the
    larger part otherwise.
    """
    flags = read(store_path)
    named = store.query(store_path, "SELECT name, node_id FROM taxonomy_nodes WHERE "
                        "version = ? AND name_source = 'flag'", (version,))  # fmt: skip
    new_nodes = dict(zip(named["name"], named["node_id"], strict=True))
    splits = store.query(store_path, "SELECT from_node, to_node, to_version FROM node_lineage "
                         "WHERE kind = 'split'")  # fmt: skip
    out: dict[str, str | None] = {}
    for row in flags.itertuples(index=False):
        if not isinstance(row.correct_node, str):
            if isinstance(row.new_node_name, str):
                out[row.item_id] = new_nodes.get(row.new_node_name, out.get(row.item_id))
            continue
        node = forward(store_path, row.correct_node, row.taxonomy_version, version)
        chain = _chain(store_path, row.taxonomy_version, version) or []
        parts = splits[(splits["from_node"] == row.correct_node)
                       & splits["to_version"].isin(chain[1:])]["to_node"]  # fmt: skip
        if node is not None and found is not None and len(parts) > 1:
            mine = found.assignment[found.assignment["document_id"] == row.item_id]
            held = Counter(n for n in mine["subcategory"] if n in set(parts))
            node = held.most_common(1)[0][0] if held else node
        out[row.item_id] = node
    return {item: node for item, node in out.items() if node is not None}


def training_rows(
    passages: list[dict],
    paths: dict[str, tuple],
    fixed: dict[str, tuple],
    weight: float = CORRECTION_WEIGHT,
) -> tuple[list[str], list[tuple], list[str], list[float]]:
    """Return texts, paths, items, and weights to train the cheap channel on.

    ``paths`` gives each passage's cluster path, the first labels. For an item in
    ``fixed``, its passages that the clusters placed somewhere other than "other" take
    the corrected path instead, with ``weight``.
    """
    texts, labels, items, weights = [], [], [], []
    for passage in passages:
        path = paths.get(passage["id"], (taxonomy.OTHER,))
        item = passage["document_id"]
        corrected = item in fixed and path != (taxonomy.OTHER,)
        texts.append(passage["text"])
        labels.append(fixed[item] if corrected else path)
        items.append(item)
        weights.append(weight if corrected else 1.0)
    return texts, labels, items, weights


def item_vectors(passages: list[dict]) -> tuple[list[str], object]:
    """Return item ids and one TF-IDF row per item, from its passages joined."""
    joined: dict[str, list[str]] = {}
    for passage in passages:
        joined.setdefault(passage["document_id"], []).append(passage["text"])
    items = sorted(joined)
    features, _ = themes.tfidf_features([" ".join(joined[i]) for i in items], min_df=1)
    return items, features


def queue_similar(
    store_path: str | Path, flag_id: int, item: str, items: Sequence[str], vectors, k: int = 20
) -> list[str]:
    """Queue the ``k`` items most like the flagged one to be tagged again; return them."""
    index = {name: i for i, name in enumerate(items)}
    if item not in index:
        return []
    similar = cosine_similarity(vectors[index[item]], vectors).ravel()
    similar[index[item]] = -1.0
    chosen = [i for i in np.argsort(-similar)[:k] if similar[i] > 0]
    store.insert(store_path, "retag_queue", [{
        "item_id": items[i], "flag_id": flag_id, "similarity": float(similar[i]),
        "queued_at": store.now()} for i in chosen])  # fmt: skip
    return [items[i] for i in chosen]


def pending(store_path: str | Path) -> list[str]:
    """Return the items waiting in the re-tag queue."""
    rows = store.query(store_path, "SELECT DISTINCT item_id FROM retag_queue WHERE done_at IS NULL")
    return list(rows["item_id"])


def done(store_path: str | Path, items: Sequence[str]) -> None:
    """Mark queued items as tagged again."""
    for item in items:
        store.execute(store_path, "UPDATE retag_queue SET done_at = ? WHERE item_id = ? AND "
                      "done_at IS NULL", (store.now(), item))  # fmt: skip


def win(item_tags: pd.DataFrame, fixed: dict[str, tuple]) -> pd.DataFrame:
    """Return the item tags with each corrected item's main path replaced by its correction."""
    out = item_tags.copy()
    main = (out["rank"] == 0) & out["target_id"].isin(fixed)
    for i in out.index[main]:
        path = list(fixed[out.at[i, "target_id"]]) + [None, None, None]
        out.loc[i, ["theme", "category", "subcategory"]] = path[:3]
    return out


def propose(store_path: str | Path, version: str, min_flags: int = 3) -> pd.DataFrame:
    """Propose changes to ``version`` from its flags, and return the pending proposals.

    * A node with ``min_flags`` or more corrected flags is proposed for a merge when two
      thirds or more of its corrections name the same other node, and for a split
      otherwise, because its items belong in several places.
    * A new node name given in ``min_flags`` or more flags is proposed as a new node.
    """
    every = read(store_path)
    every = every[every["taxonomy_version"] == version]
    fine = set(store.query(store_path, "SELECT node_id FROM taxonomy_nodes WHERE version = ? "
                           "AND level = 'subcategory'", (version,))["node_id"])  # fmt: skip
    flags = every[every["correct_node"].notna() & every["disputed_node"].isin(fine)]
    done_before = store.query(store_path, "SELECT kind, nodes FROM proposals WHERE "
                              "taxonomy_version = ?", (version,))  # fmt: skip
    seen = {json.loads(n).get("node") or json.loads(n).get("name") for n in done_before["nodes"]}
    rows = []
    for name, group in every[every["new_node_name"].notna()].groupby("new_node_name"):
        if len(group) >= min_flags and name not in seen:
            rows.append({"kind": "new node", "nodes": {"name": name,
                                                       "items": sorted(set(group["item_id"]))},
                         "reason": f"{len(group)} flags ask for a node named {name!r}"})  # fmt: skip
    for node, group in flags.groupby("disputed_node"):
        if len(group) < min_flags or node in seen:
            continue
        target, count = Counter(group["correct_node"]).most_common(1)[0]
        if count >= 2 * len(group) / 3 and target != node:
            rows.append({"kind": "merge", "nodes": {"node": node, "into": target},
                         "reason": f"{count} of {len(group)} flags move its items to {target}"})  # fmt: skip
        else:
            rows.append({"kind": "split", "nodes": {"node": node},
                         "reason": f"{len(group)} flags move its items to "
                                   f"{group['correct_node'].nunique()} different nodes"})  # fmt: skip
    store.insert(store_path, "proposals", [{
        "taxonomy_version": version, "kind": row["kind"], "nodes": json.dumps(row["nodes"]),
        "reason": row["reason"], "created_at": store.now()} for row in rows])  # fmt: skip
    return store.query(store_path, "SELECT * FROM proposals WHERE status = 'pending' AND "
                       "taxonomy_version = ? ORDER BY id", (version,))  # fmt: skip


def _next_ids(nodes: pd.DataFrame, n: int, used: set[str] = frozenset()) -> list[str]:
    """Return ``n`` fine node ids not used in ``nodes`` or in any stored version."""
    names = set(nodes["node_id"]) | set(used)
    taken = [int(name.split("-")[1]) for name in names if name.startswith("sub-")]
    start = max(taken, default=0) + 1
    return [f"sub-{start + k:03d}" for k in range(n)]


def apply_proposals(
    store_path: str | Path,
    proposal_ids: Sequence[int],
    base: taxonomy.Discovered,
    passages: list[dict],
    new_version: str,
    seed: int = 42,
) -> taxonomy.Discovered:
    """Apply proposals, in order, as one new taxonomy version; store it and return it.

    A merge moves the node's passages to the node it joins and drops the node. A split
    clusters the node's passages into two new nodes under the same parent. A new node
    from flags takes the flagged items' passages that sit in a node, under the category
    that held most of them. A new node found in "other" is not applied: it needs a
    person to say where it belongs. A proposal whose node an earlier one removed is
    skipped. Every other node keeps its id and members.
    """
    nodes = base.nodes.copy()
    assignment = base.assignment.copy()
    changes, applied, skipped = [], [], []
    texts = {p["id"]: p["text"] for p in passages}
    used = set(store.query(store_path, "SELECT DISTINCT node_id FROM taxonomy_nodes")["node_id"])
    applied_kinds: list[str] = []
    for proposal_id in proposal_ids:
        proposal = store.query(store_path, "SELECT * FROM proposals WHERE id = ?",
                               (int(proposal_id),))  # fmt: skip
        kind, spec = proposal["kind"][0], json.loads(proposal["nodes"][0])
        alive = set(nodes["node_id"])
        current = taxonomy.Discovered(new_version, nodes, assignment)
        if kind == "new node from other":
            raise ValueError("a new node found in 'other' needs a person to place it")
        if kind == "new node":
            moved = assignment["document_id"].isin(spec["items"]) & assignment["category"].notna()
            if not moved.any():
                skipped.append(int(proposal_id))
                continue
            parent = Counter(assignment.loc[moved, "category"]).most_common(1)[0][0]
            [new_id] = _next_ids(nodes, 1, used)
            assignment.loc[moved, list(taxonomy.LEVELS)] = [*current.path_of(parent), new_id]
            nodes = pd.concat([nodes, pd.DataFrame([{
                "node_id": new_id, "level": "subcategory", "parent_id": parent,
                "name": spec["name"], "name_source": "flag", "top_terms": "",
                "size": 0}])], ignore_index=True)  # fmt: skip
            changes.append({"from_node": None, "to_node": new_id, "kind": "new"})
        elif spec["node"] not in alive or spec.get("into", spec["node"]) not in alive:
            skipped.append(int(proposal_id))
            continue
        elif kind == "merge":
            members = assignment["subcategory"] == spec["node"]
            assignment.loc[members, list(taxonomy.LEVELS)] = list(current.path_of(spec["into"]))
            nodes = nodes[nodes["node_id"] != spec["node"]]
            changes.append({"from_node": spec["node"], "to_node": spec["into"], "kind": "merged"})
        else:
            node = spec["node"]
            chosen = assignment.index[assignment["subcategory"] == node]
            if len(chosen) < 4:
                skipped.append(int(proposal_id))
                continue
            try:
                features, vectorizer = themes.tfidf_features(
                    [texts[assignment.at[i, "passage_id"]] for i in chosen], min_df=1, max_df=1.0
                )
            except ValueError:  # no usable words
                skipped.append(int(proposal_id))
                continue
            with warnings.catch_warnings():  # passages all alike: found and skipped below
                warnings.simplefilter("ignore", ConvergenceWarning)
                parts = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(features)
            if len(set(parts)) < 2:
                skipped.append(int(proposal_id))
                continue
            parent = nodes.set_index("node_id").at[node, "parent_id"]
            vocabulary = vectorizer.get_feature_names_out()
            new_rows = []
            for part, new_id in enumerate(_next_ids(nodes, 2, used)):
                assignment.loc[chosen[parts == part], "subcategory"] = new_id
                weights = np.asarray(features[parts == part].mean(axis=0)).ravel()
                terms = [str(vocabulary[i]) for i in np.argsort(-weights)[:8]]
                new_rows.append({"node_id": new_id, "level": "subcategory", "parent_id": parent,
                                 "name": taxonomy.top_terms_name(terms, []),
                                 "name_source": "top terms", "top_terms": ", ".join(terms),
                                 "size": 0})  # fmt: skip
                changes.append({"from_node": node, "to_node": new_id, "kind": "split"})
            nodes = pd.concat([nodes[nodes["node_id"] != node], pd.DataFrame(new_rows)],
                              ignore_index=True)  # fmt: skip
        applied.append(int(proposal_id))
        applied_kinds.append(kind)
    sizes = Counter(assignment["subcategory"].dropna())
    fine = nodes["level"] == "subcategory"
    nodes.loc[fine, "size"] = [sizes.get(n, 0) for n in nodes.loc[fine, "node_id"]]
    changed = {c["from_node"] for c in changes}
    kept = set(base.nodes["node_id"]) & set(nodes["node_id"])
    lineage = [{"from_node": n, "to_node": n, "kind": "same"} for n in sorted(kept - changed)]
    found = taxonomy.Discovered(new_version, nodes.reset_index(drop=True), assignment,
                                parent=base.version,
                                settings={**base.settings, "proposals": applied},
                                lineage=lineage + changes)  # fmt: skip
    kinds = Counter(applied_kinds)
    note = ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())) or "nothing applied"
    taxonomy.save(store_path, found, note=note)
    for proposal_id in applied:  # a proposal applied before keeps its first version
        store.execute(store_path, "UPDATE proposals SET status = 'applied', applied_version = ? "
                      "WHERE id = ? AND status = 'pending'", (new_version, proposal_id))  # fmt: skip
    for proposal_id in skipped:
        store.execute(store_path, "UPDATE proposals SET status = 'skipped' WHERE id = ? AND "
                      "status = 'pending'", (proposal_id,))  # fmt: skip
    return found
