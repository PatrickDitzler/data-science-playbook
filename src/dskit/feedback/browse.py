"""Build a small invented world with a discovered taxonomy, and read it for browsing.

Part of the feedback context experiment, a work in progress: it may change without
notice, and the world it builds is invented.

:func:`small_world` makes the store the app's flagging page reads: a few hundred
invented items, cleaned, a taxonomy found in their text, and every item tagged by the
n-gram channel trained on the cluster labels, with no true labels. The page then only
reads that store and writes flags to it, through :func:`items` and the functions in
:mod:`dskit.feedback.flags`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from dskit.feedback import clean, readers, signal, store, synth, tag, taxonomy

#: the roll-up keeps every path the channel gives: there are no true labels to choose
#: thresholds on
NO_CUT = {"category": 0.0, "subcategory": 0.0, "second": 1.01}


def small_world(folder: str | Path, n_items: int = 300, seed: int = 42) -> Path:
    """Build the store in ``folder`` unless it is there already, and return its path."""
    folder = Path(folder)
    path = folder / "store.sqlite"
    ready = path.exists() and store.schema_version(path) == store.SCHEMA_VERSION
    if ready and not store.query(path, "SELECT version FROM taxonomy_versions").empty:
        return path
    made = synth.generate(folder / "world", n_items, seed)
    documents, segments = readers.read_all(made["exports"])
    store.load(path, documents, segments)
    passages = clean.passages(documents, segments, "rules")
    store.add_passages(path, passages)
    marks = signal.rule_scores([p["text"] for p in passages])
    found = taxonomy.discover(
        [p for p, mark in zip(passages, marks, strict=True) if mark >= 0.5], seed=seed
    )
    taxonomy.save(path, found, note="found in the text")
    tag_items(path, found, passages)
    return path


def tag_items(path: str | Path, found: taxonomy.Discovered, passages: list[dict]) -> int:
    """Train the n-gram channel on the cluster labels and corrections, tag every passage,
    roll up to items, and store both runs. Return the item run's id."""
    from dskit.feedback import flags

    fixed = {item: found.path_of(node) for item, node in
             flags.corrections(path, found.version, found).items()}  # fmt: skip
    texts, labels, items, weights = flags.training_rows(passages, found.paths(), fixed)
    channel = tag.NgramChannel().fit(texts, labels, items, weights)
    tax = found.for_tagging()
    run_id, tags, _ = tag.run(path, channel, passages, tax, "rules")
    every = sorted({p["document_id"] for p in passages})
    rolled = flags.win(tag.roll_up(passages, tags, every, NO_CUT), fixed)
    return tag.save_roll_up(path, run_id, rolled, NO_CUT, tax, "rules")


def latest_version(path: str | Path) -> str:
    """Return the newest taxonomy version that has tagged items."""
    found = store.query(path, "SELECT taxonomy_version FROM runs WHERE channel LIKE "
                        "'%rolled up' ORDER BY id DESC LIMIT 1")  # fmt: skip
    return (
        found["taxonomy_version"][0] if len(found) else taxonomy.versions(path)["version"].iloc[-1]
    )


def nodes(path: str | Path, version: str) -> pd.DataFrame:
    """Return a version's nodes, indexed by id."""
    return store.query(path, "SELECT * FROM taxonomy_nodes WHERE version = ? ORDER BY node_id",
                       (version,)).set_index("node_id")  # fmt: skip


def items(path: str | Path, version: str) -> pd.DataFrame:
    """Return one row per tagged item: its source, link, cleaned text, and main tag.

    The tag comes from the newest item run for ``version``, and a flag with a correction
    replaces it for its item, so the page always shows what the flags decided.
    """
    from dskit.feedback import flags

    run = store.query(path, "SELECT id FROM runs WHERE taxonomy_version = ? AND channel LIKE "
                      "'%rolled up' ORDER BY id DESC LIMIT 1", (version,))  # fmt: skip
    if run.empty:
        return pd.DataFrame()
    tags = store.read_tags(path, int(run["id"][0]), "item")
    named = nodes(path, version)
    found = taxonomy.Discovered(version, named.reset_index(), pd.DataFrame(
        columns=["passage_id", "document_id", *taxonomy.LEVELS]))  # fmt: skip
    fixed = {item: found.path_of(node) for item, node in flags.corrections(path, version).items()}
    tags = flags.win(tags[tags["rank"] == 0], fixed)
    documents = store.query(path, "SELECT id, source_tool, source_type, link, created_at "
                            "FROM documents").set_index("id")  # fmt: skip
    texts = store.query(path, "SELECT document_id, text FROM passages WHERE channel = 'rules' "
                        "ORDER BY document_id, position")  # fmt: skip
    joined = texts.groupby("document_id")["text"].agg("\n\n".join)
    out = tags.set_index("target_id")[list(taxonomy.LEVELS)].join(documents)
    out["text"] = joined.reindex(out.index).fillna("")
    out["node"] = [
        next((v for v in (row.subcategory, row.category, row.theme) if isinstance(v, str)), None)
        for row in out.itertuples()
    ]  # fmt: skip
    out["name"] = [named.at[n, "name"] if n in named.index else "other" for n in out["node"]]
    out["corrected"] = out.index.isin(list(fixed))
    return out.rename_axis("item")
