"""Measure cleaning, splitting, signal marking, and tagging against the planted truth.

Part of the feedback context experiment, a work in progress: the measures may change
without notice, and every number comes from invented data.

This is the only module that reads the truth folder. Cleaning, splitting, marking, and
tagging never do; they are scored here afterward. The labels a tagging channel trains
on are handed to it from here, for the labeled share only. Text is compared after the same contact
masking that cleaning applies, with case and spacing ignored.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from dskit.feedback.clean import tokens
from dskit.nlp.themes import mask_contact_details


def read_truth(truth: str | Path) -> dict[str, dict]:
    """Return the truth labels by document id."""
    path = Path(truth) / "labels.jsonl"
    with open(path, encoding="utf-8") as handle:
        return {row["id"]: row for row in map(json.loads, handle)}


def _norm(text: str) -> str:
    return " ".join(mask_contact_details(text).lower().split())


def _found(piece: str, text: str) -> bool:
    """Return whether ``piece`` appears in ``text`` as whole words."""
    return re.search(rf"(?<!\w){re.escape(_norm(piece))}(?!\w)", text) is not None


def _joined(passages: list[dict]) -> dict[str, str]:
    by_doc: dict[str, list] = defaultdict(list)
    for passage in passages:
        by_doc[passage["document_id"]].append(_norm(passage["text"]))
    return {key: "\n".join(texts) for key, texts in by_doc.items()}


def _pieces(label: dict) -> list[tuple[str, str]]:
    """Return an item's planted noise pieces with text, each distinct piece once."""
    return list(dict.fromkeys((kind, text) for kind, text in label["noise_text"]))


def labels(passages: list[dict], truth: dict[str, dict]) -> np.ndarray:
    """Return 1 for each passage holding a true signal sentence of its document, else 0."""
    out = []
    for passage in passages:
        text = _norm(passage["text"])
        signal = truth[passage["document_id"]]["signal"]
        out.append(int(any(_found(sentence, text) for sentence in signal)))
    return np.array(out)


def train_documents(documents: list[dict], share: float = 0.3, seed: int = 42) -> set[str]:
    """Return the ids of the labeled share of documents, picked the same way every run."""

    def draw(doc_id: str) -> float:
        digest = hashlib.sha256(f"{seed}:{doc_id}".encode()).hexdigest()
        return int(digest[:8], 16) / 0xFFFFFFFF

    return {doc["id"] for doc in documents if draw(doc["id"]) < share}


def cleaning(documents, segments, passages, truth) -> pd.DataFrame:
    """Return the cleaning measures by source type.

    Noise removed is the share of planted noise pieces with recorded text (each distinct
    piece once per item) no longer found in the document's passages. Signal kept is the share of true signal sentences still found there.
    Tokens are rough counts of the raw segments and of the passages.
    """
    source = {doc["id"]: doc["source_type"] for doc in documents}
    joined = _joined(passages)
    rows: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    for doc_id, label in truth.items():
        row, text = rows[source[doc_id]], joined.get(doc_id, "")
        for _kind, piece in _pieces(label):
            row["noise pieces"] += 1
            row["noise removed"] += not _found(piece, text)
        for sentence in label["signal"]:
            row["signal sentences"] += 1
            row["signal kept"] += _found(sentence, text)
    for segment in segments:
        rows[source[segment["document_id"]]]["tokens before"] += tokens(segment["raw_text"])
    for passage in passages:
        rows[source[passage["document_id"]]]["tokens after"] += passage["tokens"]
    table = pd.DataFrame(rows).T.fillna(0)
    table["noise removed %"] = 100 * table["noise removed"] / table["noise pieces"]
    table["signal kept %"] = 100 * table["signal kept"] / table["signal sentences"]
    table["tokens kept %"] = 100 * table["tokens after"] / table["tokens before"]
    return table


def noise_by_kind(documents, passages, truth) -> pd.DataFrame:
    """Return the share of planted noise removed, by kind of noise and source type."""
    source = {doc["id"]: doc["source_type"] for doc in documents}
    joined = _joined(passages)
    found = []
    for doc_id, label in truth.items():
        text = joined.get(doc_id, "")
        for kind, piece in _pieces(label):
            found.append((source[doc_id], kind, not _found(piece, text)))
    table = pd.DataFrame(found, columns=["source", "kind", "removed"])
    return table.groupby(["source", "kind"])["removed"].agg(pieces="size", removed="mean")


def duplicates(documents, passages, truth) -> pd.DataFrame:
    """Return how many planted near duplicates were found, by source type."""
    source = {doc["id"]: doc["source_type"] for doc in documents}
    flagged = {p["document_id"]: p["duplicate_of"] for p in passages if p["duplicate_of"]}
    rows: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    for doc_id, label in truth.items():
        row, said, real = rows[source[doc_id]], flagged.get(doc_id), label["duplicate_of"]
        row["planted"] += bool(real)
        row["flagged"] += bool(said)
        row["found"] += bool(real and said)
        row["right original"] += bool(real and said == real)
    return pd.DataFrame(rows).T.fillna(0).astype(int)


def marking(
    passages, true, scores: dict[str, np.ndarray], test_ids, sources, unseen: bool = False
) -> pd.DataFrame:
    """Return precision and recall of each marker on the held-out passages, by source.

    ``scores`` maps a marker name to one score per passage; a score of 0.5 or more marks
    the passage. With ``unseen``, only held-out passages whose text (ignoring case and
    spacing) appears nowhere in the labeled share count, so a model cannot score by
    remembering a passage it was trained on.
    """
    rows = []
    held = np.array([p["document_id"] in test_ids for p in passages])
    if unseen:
        seen = {_norm(p["text"]) for p, h in zip(passages, held, strict=True) if not h}
        held &= np.array([_norm(p["text"]) not in seen for p in passages])
    kinds = np.array([sources[p["document_id"]] for p in passages])
    for group in [*sorted(set(kinds)), "all"]:
        keep = held & ((kinds == group) if group != "all" else True)
        truth = true[keep].astype(bool)
        for name, values in scores.items():
            said = values[keep] >= 0.5
            hits = int((said & truth).sum())
            rows.append(
                {
                    "source": group,
                    "marker": name,
                    "passages": int(keep.sum()),
                    "with signal": int(truth.sum()),
                    "precision": hits / said.sum() if said.sum() else float("nan"),
                    "recall": hits / truth.sum() if truth.sum() else float("nan"),
                }
            )
    return pd.DataFrame(rows).set_index(["source", "marker"])


def lost_signal(cleaner, documents, segments, truth) -> pd.DataFrame:
    """Return every true signal sentence that a rule removed from its segment.

    One row per item and sentence, with the rules that changed the segment. A sentence
    removed here may still be kept from another segment of the same item.
    """
    source = {doc["id"]: doc["source_type"] for doc in documents}
    found, seen = [], set()
    for segment in segments:
        doc_id, raw = segment["document_id"], _norm(segment["raw_text"])
        for sentence in truth[doc_id]["signal"]:
            if (doc_id, sentence) in seen or not _found(sentence, raw):
                continue
            text, fired = cleaner.clean(segment)
            if _found(sentence, _norm(text)):
                continue
            seen.add((doc_id, sentence))
            found.append(
                {
                    "source": source[doc_id],
                    "item": doc_id,
                    "removed by": ", ".join(fired),
                    "signal": sentence,
                    "raw text": segment["raw_text"],
                }
            )
    return pd.DataFrame(found, columns=["source", "item", "removed by", "signal", "raw text"])


def subcategory_baseline(documents, passages, truth, labeled: set[str]) -> dict:
    """Fit a plain TF-IDF model on the labeled share and predict each item's subcategory.

    Each item's text is its passages joined. Only items whose truth names a subcategory
    (depth 3) count; items true only at theme or category level are left out. Returns
    the held-out accuracy at subcategory, category, and theme level, the share of the
    most common subcategory as chance, and the counts.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    text: dict[str, list[str]] = defaultdict(list)
    for passage in passages:
        text[passage["document_id"]].append(passage["text"])
    rows = [
        (doc["id"], " ".join(text[doc["id"]]), tuple(truth[doc["id"]]["path"]))
        for doc in documents
        if text.get(doc["id"])
        and truth[doc["id"]]["path"]
        and truth[doc["id"]].get("depth", 3) == 3
    ]
    train = [row for row in rows if row[0] in labeled]
    test = [row for row in rows if row[0] not in labeled]
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=2000),
    )
    model.fit([row[1] for row in train], [row[2][2] for row in train])
    said = model.predict([row[1] for row in test])
    paths = {row[2][2]: row[2] for row in rows}
    true = [row[2] for row in test]
    guessed = [paths[name] for name in said]
    common = pd.Series([path[2] for path in true]).value_counts(normalize=True).iloc[0]
    return {
        "train items": len(train),
        "test items": len(test),
        "subcategory accuracy": float(
            np.mean([g[2] == t[2] for g, t in zip(guessed, true, strict=True)])
        ),
        "category accuracy": float(
            np.mean([g[:2] == t[:2] for g, t in zip(guessed, true, strict=True)])
        ),
        "theme accuracy": float(
            np.mean([g[0] == t[0] for g, t in zip(guessed, true, strict=True)])
        ),
        "chance (most common subcategory)": float(common),
    }


#: the shares of items for training, choosing thresholds, and the one final score
SPLIT = {"train": 0.5, "validation": 0.1, "test": 0.4}
GRID = tuple(round(0.1 * step, 1) for step in range(10))


def split_items(documents: list[dict], seed: int = 42) -> dict[str, str]:
    """Return each item's share, ``train``, ``validation``, or ``test``, picked by a hash."""

    def draw(doc_id: str) -> float:
        digest = hashlib.sha256(f"split {seed}:{doc_id}".encode()).hexdigest()
        return int(digest[:8], 16) / 0xFFFFFFFF

    out = {}
    for doc in documents:
        value, edge = draw(doc["id"]), 0.0
        for name, share in SPLIT.items():
            edge += share
            if value < edge or name == "test":
                out[doc["id"]] = name
                break
    return out


def true_path(label: dict) -> tuple:
    """Return the path the item's text supports: cut at its depth, or ("other",) if none."""
    if not label["path"]:
        return ("other",)
    return tuple(label["path"][: label.get("depth") or 3])


def passage_paths(passages: list[dict], truth: dict, items: set[str]) -> list[tuple]:
    """Return (text, path, item) for each passage of the labeled ``items``, to train on.

    A passage that holds a true signal sentence gets its item's path, cut at the item's
    depth; any other passage gets ("other",). Items that raise two issues are left out,
    because the truth does not say which sentence belongs to which issue.
    """
    chosen = [p for p in passages if p["document_id"] in items
              and not truth[p["document_id"]]["second_path"]]  # fmt: skip
    signal = labels(chosen, truth)
    return [
        (p["text"], true_path(truth[p["document_id"]]) if found else ("other",), p["document_id"])
        for p, found in zip(chosen, signal, strict=True)
    ]


def _paths(item_tags: pd.DataFrame) -> dict[str, list[tuple]]:
    out: dict[str, list[tuple]] = defaultdict(list)
    for row in item_tags.sort_values(["target_id", "rank"]).itertuples(index=False):
        path = tuple(
            v for v in (row.theme, row.category, row.subcategory) if isinstance(v, str) and v
        )
        out[row.target_id].append(path)
    return out


def tagging(item_tags: pd.DataFrame, truth: dict, items, sources: dict | None = None) -> dict:
    """Return the tagging measures for ``items``, from rolled-up item tags.

    * theme, category, subcategory: the share right at that level, among items whose
      text supports the level (a path that stops above it counts as wrong);
    * path: the share whose main path equals the true path cut at the item's depth, so a
      vague item is right only when the path stops at its depth;
    * overreach: among vague items, the share whose main path goes deeper than the text;
    * second issue found: among items with two issues, the share whose second true path
      is one of the item's paths, to subcategory level;
    * by source: path accuracy per source type, when ``sources`` is given.
    """
    found = _paths(item_tags)
    rows = []
    for item in items:
        label, true = truth[item], true_path(truth[item])
        said = found.get(item) or [()]
        main = said[0]
        second = tuple(label["second_path"]) if label["second_path"] else None
        rows.append({
            "source": (sources or {}).get(item, ""),
            "theme": main[:1] == true[:1],
            "category": main[:2] == true[:2] if len(true) >= 2 else None,
            "subcategory": main == true if len(true) == 3 else None,
            "path": main == true,
            "overreach": len(main) > len(true) if label["path"] and len(true) < 3 else None,
            "second issue found": second in said if second else None,
        })  # fmt: skip
    table = pd.DataFrame(rows)
    measures = ["theme", "category", "subcategory", "path", "overreach", "second issue found"]
    out = {"items": len(table)}
    for name in measures:
        values = table[name].dropna()
        out[name] = float(values.astype(bool).mean()) if len(values) else None
    if sources:
        out["by source"] = table.groupby("source")["path"].mean().to_dict()
    return out


def majority(truth: dict, train, items) -> dict:
    """Return the tagging measures of always answering the most common node in ``train``.

    Each level uses its own most common node among the training items whose text reaches
    that level, and is scored on the same items as :func:`tagging`.
    """
    paths = [true_path(truth[item]) for item in sorted(train)]  # ties break the same way
    found = [true_path(truth[item]) for item in items]
    out: dict = {"items": len(found)}
    for depth, level in enumerate(("theme", "category", "subcategory")):
        common = Counter(path[: depth + 1] for path in paths if len(path) > depth)
        guess = common.most_common(1)[0][0]
        known = [path for path in found if len(path) > depth]
        out[level] = float(np.mean([path[: depth + 1] == guess for path in known]))
    guess = Counter(paths).most_common(1)[0][0]
    out["path"] = float(np.mean([path == guess for path in found]))
    out["guess"] = " > ".join(guess)
    return out


def choose_thresholds(passages, tags, truth: dict, items, roll_up) -> dict[str, float]:
    """Return the roll-up thresholds that score best on the validation ``items``.

    The category and subcategory thresholds maximize path accuracy, with the subcategory
    threshold at least the category one; then the secondary threshold maximizes the F1
    of secondary paths on items with two issues. When no secondary path is ever right,
    the threshold stays above 1, so no secondary path is given. ``roll_up``
    is :func:`dskit.feedback.tag.roll_up`, passed in so this module needs no channel.
    """
    items = list(items)
    best, chosen = -1.0, {"category": 0.0, "subcategory": 0.0, "second": 1.01}
    for category in GRID:
        for subcategory in GRID:
            if subcategory < category:
                continue
            trial = {"category": category, "subcategory": subcategory, "second": 1.01}
            right = tagging(roll_up(passages, tags, items, trial), truth, items)["path"]
            if right > best:
                best, chosen = right, trial
    two = [item for item in items if truth[item]["second_path"]]
    best = -1.0
    for second in (1.01, *GRID):
        trial = {**chosen, "second": second}
        found = _paths(roll_up(passages, tags, items, trial))
        said = sum(len(found.get(item, [])) - 1 for item in items)
        right = sum(tuple(truth[i]["second_path"]) in found.get(i, [])[1:] for i in two)
        precision = right / said if said else 0.0
        recall = right / len(two) if two else 0.0
        f1 = 2 * precision * recall / (precision + recall) if right else 0.0
        if f1 > best:
            best, chosen = f1, trial
    return chosen


def passage_truth(passages: list[dict], truth: dict) -> dict[str, tuple]:
    """Return the true path of each passage that holds a signal sentence of an item with
    one issue, cut at the item's depth. Passages with no signal, or from two-issue items,
    are left out, because their true node is not known."""
    chosen = [p for p in passages if not truth[p["document_id"]]["second_path"]]
    found = labels(chosen, truth)
    return {
        p["id"]: true_path(truth[p["document_id"]])
        for p, signal in zip(chosen, found, strict=True)
        if signal and truth[p["document_id"]]["path"]
    }


def discovery(assignment: pd.DataFrame, passages: list[dict], truth: dict) -> pd.DataFrame:
    """Return how well discovered nodes line up with true nodes, at each level.

    Scored on passages with a known true node at that level (see :func:`passage_truth`)
    that the taxonomy did not put in "other". Purity is the share of passages whose
    node's most common true node is their own. The adjusted Rand index is 0 for a
    random match and 1 for a perfect one. ``found`` counts true nodes that are the most
    common true node of at least one discovered node.
    """
    from sklearn.metrics import adjusted_rand_score

    known = passage_truth(passages, truth)
    nodes = assignment.set_index("passage_id")
    rows = []
    for depth, level in enumerate(("theme", "category", "subcategory")):
        pairs = [(nodes.at[pid, level], path[depth]) for pid, path in known.items()
                 if pid in nodes.index and len(path) > depth and isinstance(nodes.at[pid, level], str)]  # fmt: skip
        table = pd.DataFrame(pairs, columns=["node", "true"])
        majority = table.groupby("node")["true"].agg(lambda t: t.value_counts().index[0])
        every = {path[depth] for path in map(true_path, truth.values()) if len(path) > depth
                 and path[0] != "other"}  # fmt: skip
        rows.append({
            "level": level,
            "discovered nodes": table["node"].nunique(),
            "true nodes": len(every),
            "passages scored": len(table),
            "purity": float((table["node"].map(majority) == table["true"]).mean()),
            "adjusted Rand index": float(adjusted_rand_score(table["true"], table["node"])),
            "true nodes found": len(set(majority)),
        })  # fmt: skip
    return pd.DataFrame(rows).set_index("level")


def never_found(assignment: pd.DataFrame, passages: list[dict], truth: dict) -> list[str]:
    """Return the true subcategories that are not the most common one in any fine node."""
    known = passage_truth(passages, truth)
    nodes = assignment.set_index("passage_id")["subcategory"]
    table = pd.DataFrame([(nodes.get(pid), path[2]) for pid, path in known.items()
                          if len(path) == 3 and isinstance(nodes.get(pid), str)], columns=["node", "true"])  # fmt: skip
    found = set(table.groupby("node")["true"].agg(lambda t: t.value_counts().index[0]))
    every = {path[2] for path in map(true_path, truth.values()) if len(path) == 3}
    return sorted(every - found)


def agreement(first: pd.DataFrame, second: pd.DataFrame) -> dict[str, float]:
    """Return the adjusted Rand index between two assignments, per level, on the passages
    both placed outside "other"."""
    from sklearn.metrics import adjusted_rand_score

    both = first.merge(second, on="passage_id", suffixes=("_a", "_b"))
    out = {}
    for level in ("theme", "category", "subcategory"):
        kept = both[both[f"{level}_a"].notna() & both[f"{level}_b"].notna()]
        out[level] = float(adjusted_rand_score(kept[f"{level}_a"], kept[f"{level}_b"]))
    return out


def node_meaning(assignment: pd.DataFrame, passages: list[dict], truth: dict, items) -> dict:
    """Return each discovered node's most common true node at its level, from the passages
    of ``items`` only, so a discovered path can be scored in true names."""
    known = passage_truth([p for p in passages if p["document_id"] in set(items)], truth)
    nodes = assignment.set_index("passage_id")
    out = {"other": "other"}
    for depth, level in enumerate(("theme", "category", "subcategory")):
        pairs = [(nodes.at[pid, level], path[depth]) for pid, path in known.items()
                 if pid in nodes.index and len(path) > depth and isinstance(nodes.at[pid, level], str)]  # fmt: skip
        table = pd.DataFrame(pairs, columns=["node", "true"])
        out.update(table.groupby("node")["true"].agg(lambda t: t.value_counts().index[0]))
    return out


def in_true_names(item_tags: pd.DataFrame, meaning: dict) -> pd.DataFrame:
    """Return item tags with each discovered node replaced by its true meaning."""
    out = item_tags.copy()
    for level in ("theme", "category", "subcategory"):
        out[level] = [meaning.get(v, "unknown") if isinstance(v, str) else None
                      for v in out[level]]  # fmt: skip
    return out


def homes(assignment: pd.DataFrame, passages: list[dict], truth: dict, items) -> dict:
    """Return, for each true subcategory, the discovered fine node a person would pick as
    its home: of the nodes whose meaning is that subcategory, the one holding most of its
    passages from ``items``. A subcategory no node means has no home."""
    meaning = node_meaning(assignment, passages, truth, items)
    known = passage_truth([p for p in passages if p["document_id"] in set(items)], truth)
    nodes = assignment.set_index("passage_id")["subcategory"]
    counts = Counter(
        (path[2], nodes.get(pid)) for pid, path in known.items()
        if len(path) == 3 and isinstance(nodes.get(pid), str)
    )  # fmt: skip
    out: dict[str, tuple[int, str]] = {}
    for (true, node), count in counts.items():
        if meaning.get(node) == true and (count, node) > out.get(true, (0, "")):
            out[true] = (count, node)
    return {true: node for true, (_, node) in out.items()}


def simulate_flags(
    item_tags: pd.DataFrame,
    truth: dict,
    meaning: dict,
    home: dict,
    candidates,
    n: int,
    wrong_share: float = 0.1,
    seed: int = 42,
) -> list[dict]:
    """Return ``n`` flags a simulated person would make, using the truth.

    The person looks at items from ``candidates`` in a fixed random order and flags those
    whose main tag, in true names, is wrong at subcategory level. Only items whose text
    names a subcategory are flagged. The correction is the item's true subcategory's
    home node (see :func:`homes`). When it has none, the person proposes a new node
    named after the true subcategory instead. A ``wrong_share`` of corrections name a
    random node, as a person sometimes would.
    """
    rng = np.random.default_rng(seed)
    order = list(candidates)
    rng.shuffle(order)
    main = in_true_names(item_tags[item_tags["rank"] == 0], meaning).set_index("target_id")
    raw = item_tags[item_tags["rank"] == 0].set_index("target_id")
    fine_nodes = sorted(set(home.values()))
    flags = []
    for item in order:
        if len(flags) == n:
            break
        true = true_path(truth[item])
        if len(true) < 3 or item not in main.index:
            continue
        if main.loc[item, "subcategory"] == true[2]:
            continue
        correct, new_name = home.get(true[2]), None
        if rng.random() < wrong_share:
            correct = fine_nodes[rng.integers(len(fine_nodes))]
        elif correct is None:
            new_name = true[2]
        disputed = raw.loc[item, "subcategory"]
        flags.append({"item_id": item, "disputed": disputed if isinstance(disputed, str)
                      else None, "correct": correct, "new_name": new_name})  # fmt: skip
    return flags


# ---- stage 5: questions with known answers, for context packs ---------------------------

#: Each question comes with the scorer's own reading of it, in the truth's terms. The
#: parser never sees these readings.
QUESTIONS = [
    (
        "What are the current pain points since the last release?",
        {"since_release": "last", "kind": "problem"},
    ),
    (
        "What are the most frequent requests in sales demos?",
        {"source_type": "sales call", "kind": "request"},
    ),
    ("Which support tickets are slow to resolve?", {"source_type": "support ticket", "slow": True}),
    (
        "Which issues does support handle repeatedly, where a feature could cut the volume?",
        {"source_type": "support ticket"},
    ),
    ("What do enterprise customers complain about?", {"segment": "enterprise", "kind": "problem"}),
    ("What do small business customers ask for?", {"segment": "small business", "kind": "request"}),
    (
        "What do people want on the feedback board?",
        {"source_type": "feature request", "kind": "request"},
    ),
    ("What comes up in customer interviews?", {"source_type": "customer interview"}),
    ("What do survey answers mention?", {"source_type": "survey answer"}),
    ("What does the team say in internal chat?", {"source_type": "internal message"}),
    ("What came up after release 4.3?", {"after_release": "4.3"}),
    (
        "What billing problems do customers on the free plan have?",
        {"plan": "free", "theme": "Account and billing", "kind": "problem"},
    ),
    ("What do people say about exports?", {"category": "Exports"}),
    (
        "What do phone support tickets raise in the last three months?",
        {"source_type": "support ticket", "origin_channel": "phone", "last_days": 90},
    ),
    ("What are the problems with dashboards?", {"category": "Dashboards", "kind": "problem"}),
    ("What do customers think about the weather in Lisbon?", {"unreadable": True}),
]


def _kinds(label: dict, bank: dict, path) -> set[str]:
    """Return "problem" and or "request" for one of an item's true paths, from the item's
    true signal sentences that use that subcategory's phrases."""
    found = set()
    if path and len(path) == 3:
        for sentence in label["signal"]:
            said = set(re.findall(r"[a-z]+", sentence.lower()))
            for kind in ("problems", "requests"):
                for phrase in bank[path[2]][kind]:
                    words = set(re.findall(r"[a-z]+", phrase.lower()))
                    if len(words & said) >= 0.7 * len(words):
                        found.add(kind[:-1])
    return found


def expected_nodes(reading: dict, truth: dict, documents: list[dict], releases: list[dict],
                   n: int = 3) -> list[str]:  # fmt: skip
    """Return the ``n`` true subcategories most often raised by the items a question is
    about, in the scorer's own reading of the question."""
    from dskit.feedback import synth

    if reading.get("unreadable"):
        return []
    bank = {row["subcategory"]: row for row in synth.taxonomy()}
    when = {d["id"]: pd.Timestamp(d["created_at"]).tz_convert(None) for d in documents}
    end = max(when.values()).normalize() + pd.Timedelta(days=1)
    dates = [pd.Timestamp(r["released_on"]) for r in releases]
    start = stop = None
    if reading.get("since_release") == "last":
        start = max(d for d in dates if d < end)
    if "after_release" in reading:
        at = [r["version"] for r in releases].index(reading["after_release"])
        start, stop = dates[at], dates[at + 1] if at + 1 < len(dates) else None
    if "last_days" in reading:
        start = end - pd.Timedelta(days=reading["last_days"])
    hours = pd.Series({d["id"]: d["fields"].get("time_to_resolve_hours") for d in documents
                       if d["source_type"] == "support ticket"}, dtype=float)  # fmt: skip
    slow = set(hours[hours >= hours.quantile(0.75)].index)
    counts: Counter = Counter()
    for doc in documents:
        label = truth.get(doc["id"])
        fields = doc["fields"]
        checks = [
            label is not None,
            start is None or when[doc["id"]] >= start,
            stop is None or when[doc["id"]] < stop,
            reading.get("source_type") in (None, doc["source_type"]),
            reading.get("origin_channel") in (None, doc["origin_channel"]),
            reading.get("segment") in (None, fields.get("customer_segment")),
            reading.get("plan") in (None, fields.get("customer_plan")),
            not reading.get("slow") or doc["id"] in slow,
        ]  # fmt: skip
        if not all(checks):
            continue
        for path in (label["path"], label["second_path"]):
            if not path or len(path) < 3:
                continue
            if reading.get("theme") not in (None, path[0]):
                continue
            if reading.get("category") not in (None, path[1]):
                continue
            if "kind" in reading and reading["kind"] not in _kinds(label, bank, path):
                continue
            counts[path[2]] += 1
    return [node for node, _ in counts.most_common(n)]


def pack_scores(listed: list[str], expected: list[str], tokens: int, budget: int) -> dict:
    """Return how many expected nodes a pack lists, whether it lists the first, and
    whether it stayed within its budget."""
    found = len(set(listed) & set(expected))
    return {
        "expected found": found,
        "share found": found / len(expected) if expected else None,
        "first found": bool(expected) and expected[0] in listed,
        "within budget": tokens <= budget,
    }
