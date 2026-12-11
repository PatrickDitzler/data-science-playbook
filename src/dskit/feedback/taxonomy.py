"""Find a three-level taxonomy in the signal passages, with no labels, and keep its versions.

Part of the feedback context experiment, a work in progress: the method, the ids, and
the tables may change without notice, and every result comes from invented data.

:func:`discover` reads passage texts only. It weighs words with TF-IDF and compresses
them, as :mod:`dskit.nlp.themes` does, clusters the passages into fine nodes with
k-means, and joins the fine nodes into categories and themes with the hierarchical
clustering in :mod:`dskit.cluster.segmentation`. Passages that sit far from every
fine node go to an "other" node, which is clustered again to propose new nodes.

Each node is named from its top terms. ``namer`` is the place for something better,
such as a chat model, to write names later: it takes a node's top terms and example
texts and returns a name. A node keeps its id from the previous version when most of
its members are the same, so tags and flags can follow it from version to version.
:func:`save` stores a version, its nodes, how each node came from the previous version,
and the passages' nodes as a run in the ``tags`` table.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

from dskit.cluster import segmentation
from dskit.feedback import store, tag
from dskit.nlp import themes

LEVELS = tag.LEVELS
OTHER = tag.OTHER
METHOD = "tf-idf, k-means fine nodes, ward joins"


def sizes_for(n_passages: int) -> tuple[int, int, int]:
    """Return how many themes, categories, and fine nodes to look for.

    A fixed rule on the number of passages, not a choice made by looking at any answer:
    fine nodes grow with the square root of the passages, and each level above has a
    third as many.
    """
    fine = int(min(80, max(6, round(math.sqrt(n_passages / 2)))))
    middle = max(3, fine // 3)
    return max(2, middle // 3), middle, fine


def top_terms_name(terms: Sequence[str], examples: Sequence[str]) -> str:
    """The default namer: the first three top terms that add something new."""
    return " / ".join(themes.name_terms(list(terms), 3))


@dataclass
class Discovered:
    """One taxonomy version: its nodes, and the node path of every passage."""

    version: str
    nodes: pd.DataFrame  # node_id, level, parent_id, name, name_source, top_terms, size
    assignment: pd.DataFrame  # passage_id, document_id, theme, category, subcategory
    proposals: list[dict] = field(default_factory=list)  # new nodes found in "other"
    parent: str | None = None
    settings: dict = field(default_factory=dict)
    lineage: list[dict] = field(default_factory=list)

    def paths(self) -> dict[str, tuple]:
        """Return each passage's node path, ``("other",)`` for one that fits nothing."""
        out = {}
        for row in self.assignment.itertuples(index=False):
            path = tuple(
                v for v in (row.theme, row.category, row.subcategory) if isinstance(v, str)
            )
            out[row.passage_id] = path or (OTHER,)
        return out

    def path_of(self, node_id: str) -> tuple:
        """Return the path from the theme down to ``node_id``."""
        parents = dict(zip(self.nodes["node_id"], self.nodes["parent_id"], strict=True))
        path = [node_id]
        while isinstance(parents.get(path[0]), str):
            path.insert(0, parents[path[0]])
        return tuple(path)

    def for_tagging(self) -> tag.Taxonomy:
        """Return the taxonomy in the shape the tagging channels read; names as definitions."""
        nodes = self.nodes.set_index("node_id")
        rows = [("theme", OTHER, "", "", "fits no other node")]
        for node in self.nodes.itertuples(index=False):
            if node.level == "theme":
                rows.append(("theme", node.node_id, "", "", node.name))
            elif node.level == "category":
                rows.append(("category", node.parent_id, node.node_id, "", node.name))
            else:
                theme = nodes.loc[node.parent_id, "parent_id"]
                rows.append(("subcategory", theme, node.parent_id, node.node_id, node.name))
        table = pd.DataFrame(rows, columns=["level", *LEVELS, "definition"])
        return tag.Taxonomy(table, self.version)


def _profile(features, members: np.ndarray) -> np.ndarray:
    return np.asarray(features[members].mean(axis=0)).ravel()


def _match_ids(
    groups: dict[int, set[str]], previous: dict[str, set[str]], prefix: str, taken: set[str]
) -> tuple[dict[int, str], dict[int, str]]:
    """Give each new group the id of the previous node it overlaps most, when the overlap
    (members in both over members in either) is at least half; else a new id. Return the
    ids and, for groups that kept an id, the kind "same"."""
    pairs = []
    for key, members in groups.items():
        for node_id, old in previous.items():
            overlap = len(members & old) / max(1, len(members | old))
            if overlap >= 0.5:
                pairs.append((overlap, key, node_id))
    ids, kinds, used = {}, {}, set()
    for _, key, node_id in sorted(pairs, reverse=True):
        if key not in ids and node_id not in used:
            ids[key], kinds[key] = node_id, "same"
            used.add(node_id)
    counter = 1 + max([int(i.split("-")[1]) for i in taken if i.startswith(prefix)] or [0])
    for key in sorted(groups):
        if key not in ids:
            ids[key], kinds[key] = f"{prefix}-{counter:03d}", "new"
            counter += 1
    return ids, kinds


def discover(
    passages: list[dict],
    seed: int = 42,
    previous: Discovered | None = None,
    version: str = "v1",
    namer: Callable[[Sequence[str], Sequence[str]], str] | None = None,
    other_share: float = 0.1,
    sizes: tuple[int, int, int] | None = None,
) -> Discovered:
    """Return a taxonomy found in the passages' text alone.

    The ``other_share`` of passages that sit farthest from their fine node, and those
    with no usable words, go to "other". ``previous`` lets nodes keep their ids.
    """
    namer = namer or top_terms_name
    texts = [p["text"] for p in passages]
    features, vectorizer = themes.tfidf_features(texts, max_features=5000, min_df=2)
    vocabulary = vectorizer.get_feature_names_out()
    reduced = themes._reduce(features, seed)
    n_top, n_mid, n_fine = sizes or sizes_for(len(passages))
    model = KMeans(n_clusters=n_fine, n_init=10, random_state=seed).fit(reduced)
    fine = model.labels_
    strength = (reduced * normalize(model.cluster_centers_)[fine]).sum(axis=1)
    empty = np.asarray(features.sum(axis=1)).ravel() == 0
    cut = np.quantile(strength[~empty], other_share) if (~empty).any() else 0.0
    other = empty | (strength < cut)
    centers = pd.DataFrame(normalize(model.cluster_centers_))
    linkage = segmentation.hierarchical_linkage(centers, method="ward")
    middle_of = segmentation.cut_tree(linkage, n_mid).to_numpy()  # per fine node, 1 to n_mid
    top_of = segmentation.cut_tree(linkage, n_top).to_numpy()
    ids_of = np.array([p["id"] for p in passages])

    previous_members: dict[str, dict[str, set[str]]] = {level: {} for level in LEVELS}
    taken: set[str] = set()
    if previous is not None:
        taken = set(previous.nodes["node_id"])
        for level in LEVELS:
            for node_id, rows in previous.assignment.groupby(level):
                if node_id:
                    previous_members[level][node_id] = set(rows["passage_id"])
    keys = {
        "theme": top_of[fine],
        "category": middle_of[fine] + 1000 * top_of[fine],  # nest each category in one theme
        "subcategory": fine,
    }
    named: dict[str, dict[int, str]] = {}
    lineage, rows = [], []
    for level, prefix in zip(LEVELS, ("theme", "cat", "sub"), strict=True):
        groups = {int(k): set(ids_of[(keys[level] == k) & ~other]) for k in np.unique(keys[level])}
        groups = {k: v for k, v in groups.items() if v}
        ids, kinds = _match_ids(groups, previous_members[level], prefix, taken)
        named[level] = ids
        for key, node_id in ids.items():
            members = np.flatnonzero((keys[level] == key) & ~other)
            weights = _profile(features, members)
            terms = [str(vocabulary[i]) for i in np.argsort(-weights)[:8]]
            examples = [texts[i] for i in members[:3]]
            rows.append({"node_id": node_id, "level": level, "key": key,
                         "name": namer(terms, examples) or node_id,
                         "name_source": "top terms" if namer is top_terms_name else "namer",
                         "top_terms": ", ".join(terms), "size": len(members)})  # fmt: skip
            lineage.append({"from_node": node_id if kinds[key] == "same" else None,
                            "to_node": node_id, "kind": kinds[key]})  # fmt: skip
    nodes = pd.DataFrame(rows)
    parent = {}
    for f in range(n_fine):
        parent[("subcategory", f)] = named["category"].get(int(keys["category"][fine == f][0]))
    for key in named["category"]:
        parent[("category", key)] = named["theme"][key // 1000]
    nodes["parent_id"] = [parent.get((row.level, row.key)) for row in nodes.itertuples()]
    nodes = nodes.drop(columns="key")[["node_id", "level", "parent_id", "name", "name_source",
                                       "top_terms", "size"]]  # fmt: skip
    if previous is not None:
        kept = set(nodes["node_id"])
        lineage += [{"from_node": node_id, "to_node": None, "kind": "dropped"}
                    for node_id in previous.nodes["node_id"] if node_id not in kept]  # fmt: skip
    assignment = pd.DataFrame({
        "passage_id": ids_of,
        "document_id": [p["document_id"] for p in passages],
        **{level: [None if o else named[level][int(k)] for k, o in zip(keys[level], other,
                                                                       strict=True)]
           for level in LEVELS},
    })  # fmt: skip
    proposals = _propose_new(features, reduced, other & ~empty, texts, vocabulary, seed, namer)
    return Discovered(version, nodes, assignment, proposals,
                      parent=previous.version if previous is not None else None,
                      settings={"seed": seed, "sizes": [n_top, n_mid, n_fine],
                                "other share": other_share, "passages": len(passages)},
                      lineage=lineage)  # fmt: skip


def _propose_new(features, reduced, other, texts, vocabulary, seed, namer) -> list[dict]:
    """Cluster the "other" passages again; each group of 20 or more is a proposed node."""
    members = np.flatnonzero(other)
    if len(members) < 40:
        return []
    k = min(5, len(members) // 40)
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(reduced[members])
    proposals = []
    for group in range(k):
        chosen = members[labels == group]
        if len(chosen) < 20:
            continue
        weights = _profile(features, chosen)
        terms = [str(vocabulary[i]) for i in np.argsort(-weights)[:8]]
        proposals.append({"name": namer(terms, [texts[i] for i in chosen[:3]]),
                          "top terms": ", ".join(terms), "size": len(chosen)})  # fmt: skip
    return sorted(proposals, key=lambda p: -p["size"])


def save(store_path: str | Path, found: Discovered, note: str = "") -> int:
    """Store a version: its nodes, its lineage, its "other" proposals, and the passages'
    nodes as a run of the ``tags`` table. Return that run's id."""
    store.insert(store_path, "taxonomy_versions", [{
        "version": found.version, "parent": found.parent, "method": METHOD,
        "settings": json.dumps(found.settings, sort_keys=True), "note": note,
        "created_at": store.now()}])  # fmt: skip
    store.insert(store_path, "taxonomy_nodes",
                 [{"version": found.version, **row} for row in
                  found.nodes.replace({np.nan: None}).to_dict("records")])  # fmt: skip
    store.insert(store_path, "node_lineage",
                 [{"from_version": found.parent if row["from_node"] else None,
                   "to_version": found.version, **row} for row in found.lineage])  # fmt: skip
    store.insert(store_path, "proposals",
                 [{"taxonomy_version": found.version, "kind": "new node from other",
                   "nodes": json.dumps(p), "reason": f"{p['size']} passages fit no node",
                   "created_at": store.now()} for p in found.proposals])  # fmt: skip
    run_id, _ = store.start_run(store_path, "discovered taxonomy", METHOD, found.version,
                                "rules", found.settings)  # fmt: skip
    rows = [{"target": "passage", "target_id": row.passage_id, "rank": 0,
             "theme": row.theme or OTHER, "category": row.category,
             "subcategory": row.subcategory} for row in found.assignment.itertuples()]  # fmt: skip
    store.add_tags(store_path, run_id, rows)
    store.finish_run(store_path, run_id)
    return run_id


def load(store_path: str | Path, version: str, passages: list[dict]) -> Discovered:
    """Read a stored version back, with its passages' nodes."""
    info = store.query(store_path, "SELECT * FROM taxonomy_versions WHERE version = ?",
                       (version,))  # fmt: skip
    nodes = store.query(store_path, "SELECT node_id, level, parent_id, name, name_source, "
                        "top_terms, size FROM taxonomy_nodes WHERE version = ?", (version,))  # fmt: skip
    run = store.query(store_path, "SELECT id FROM runs WHERE channel = 'discovered taxonomy' "
                      "AND taxonomy_version = ? ORDER BY id DESC LIMIT 1", (version,))  # fmt: skip
    tags = store.read_tags(store_path, int(run["id"][0])).set_index("target_id")
    item_of = {p["id"]: p["document_id"] for p in passages}
    assignment = pd.DataFrame({
        "passage_id": tags.index,
        "document_id": [item_of.get(pid) for pid in tags.index],
        "theme": [None if t == OTHER else t for t in tags["theme"]],
        "category": list(tags["category"]),
        "subcategory": list(tags["subcategory"]),
    })  # fmt: skip
    return Discovered(version, nodes.replace({np.nan: None}), assignment,
                      parent=info["parent"][0], settings=json.loads(info["settings"][0]))  # fmt: skip


def versions(store_path: str | Path) -> pd.DataFrame:
    """Return the stored versions, oldest first, with their node counts."""
    return store.query(
        store_path,
        "SELECT v.version, v.parent, v.note, v.created_at, COUNT(n.node_id) AS nodes "
        "FROM taxonomy_versions v LEFT JOIN taxonomy_nodes n USING (version) "
        "GROUP BY v.version ORDER BY v.created_at, v.version",
    )
