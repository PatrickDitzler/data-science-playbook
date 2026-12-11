"""Measure cleaning, splitting, and signal marking against the planted truth.

Part of the feedback context experiment, a work in progress: the measures may change
without notice, and every number comes from invented data.

This is the only module that reads the truth folder. Cleaning, splitting, and marking
never do; they are scored here afterward. Text is compared after the same contact
masking that cleaning applies, with case and spacing ignored.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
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
