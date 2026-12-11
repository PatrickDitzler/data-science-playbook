"""Keep the documents and segments in one SQLite file, through the standard library.

Part of the feedback context experiment, a work in progress: the schema may change
without notice. ``PRAGMA user_version`` holds :data:`SCHEMA_VERSION`, so a later version
of this module can tell an old file apart and add to it.

``documents`` and ``segments`` hold what the readers returned, and nothing later
rewrites them: ``raw_text`` stays exactly as exported. Version 2 adds two tables that
point at them by id. ``passages`` holds cleaned text, one set per cleaning channel and
version, so cleaning can be rerun and compared. ``signal_marks`` holds each marker's
score per passage. Version 3 adds ``runs``, one row per tagging run (channel, model,
taxonomy version, cleaning channel, and settings), and ``tags``, one row per path a run
put on a passage or an item. A run with the same channel and settings is found again
and resumed, and rows are only ever added, so no run overwrites another. Version 4 adds
a discovered taxonomy: ``taxonomy_versions`` and ``taxonomy_nodes`` (a node keeps its
id across versions while its members mostly stay the same), ``node_lineage`` (how each
node of one version came from the last: same, new, split, merged, or dropped),
``flags`` (a person says an item's tag is wrong, and may name the right node),
``retag_queue`` (items similar to a flagged one, to tag again), and ``proposals``
(splits, merges, and new nodes, applied as a new version, never in place). Version 5
adds ``releases``, the product's release dates, so a question can ask about the time
since a release.
``fields``, ``rules``, and ``settings`` are JSON text.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = 5
SCHEMA = """
CREATE TABLE documents (
    id             TEXT PRIMARY KEY,
    source_tool    TEXT NOT NULL,
    source_type    TEXT NOT NULL,
    origin_channel TEXT,
    link           TEXT,
    customer       TEXT,
    created_at     TEXT NOT NULL,
    fields         TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE segments (
    id           TEXT PRIMARY KEY,
    document_id  TEXT NOT NULL REFERENCES documents (id),
    position     INTEGER NOT NULL,
    speaker_role TEXT,
    raw_text     TEXT NOT NULL,
    UNIQUE (document_id, position)
);
CREATE INDEX documents_by_tool_and_time ON documents (source_tool, created_at);
CREATE INDEX documents_by_customer ON documents (customer);
"""
#: what version 2 adds to a version 1 file
SCHEMA_2 = """
CREATE TABLE IF NOT EXISTS passages (
    id              TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL REFERENCES documents (id),
    channel         TEXT NOT NULL,
    channel_version TEXT NOT NULL,
    position        INTEGER NOT NULL,
    first_segment   INTEGER NOT NULL,
    last_segment    INTEGER NOT NULL,
    speaker_role    TEXT,
    text            TEXT NOT NULL,
    tokens          INTEGER NOT NULL,
    rules           TEXT NOT NULL DEFAULT '[]',
    duplicate_of    TEXT REFERENCES documents (id),
    UNIQUE (document_id, channel, channel_version, position)
);
CREATE TABLE IF NOT EXISTS signal_marks (
    passage_id     TEXT NOT NULL REFERENCES passages (id) ON DELETE CASCADE,
    marker         TEXT NOT NULL,
    marker_version TEXT NOT NULL,
    score          REAL NOT NULL,
    PRIMARY KEY (passage_id, marker, marker_version)
);
CREATE INDEX IF NOT EXISTS passages_by_channel ON passages (channel, channel_version);
"""
#: what version 3 adds: tagging runs, and the tags each run put on passages and items
SCHEMA_3 = """
CREATE TABLE IF NOT EXISTS runs (
    id               INTEGER PRIMARY KEY,
    key              TEXT NOT NULL UNIQUE,
    channel          TEXT NOT NULL,
    model            TEXT NOT NULL,
    taxonomy_version TEXT NOT NULL,
    cleaning_channel TEXT NOT NULL,
    settings         TEXT NOT NULL DEFAULT '{}',
    started_at       TEXT NOT NULL,
    finished_at      TEXT
);
CREATE TABLE IF NOT EXISTS tags (
    run_id                 INTEGER NOT NULL REFERENCES runs (id),
    target                 TEXT NOT NULL CHECK (target IN ('passage', 'item')),
    target_id              TEXT NOT NULL,
    rank                   INTEGER NOT NULL DEFAULT 0,
    theme                  TEXT,
    category               TEXT,
    subcategory            TEXT,
    confidence_theme       REAL,
    confidence_category    REAL,
    confidence_subcategory REAL,
    cost                   REAL,
    seconds                REAL,
    PRIMARY KEY (run_id, target, target_id, rank)
);
"""
#: what version 4 adds: discovered taxonomies, flags, the re-tag queue, and proposals
SCHEMA_4 = """
CREATE TABLE IF NOT EXISTS taxonomy_versions (
    version    TEXT PRIMARY KEY,
    parent     TEXT REFERENCES taxonomy_versions (version),
    method     TEXT NOT NULL,
    settings   TEXT NOT NULL DEFAULT '{}',
    note       TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS taxonomy_nodes (
    version     TEXT NOT NULL REFERENCES taxonomy_versions (version),
    node_id     TEXT NOT NULL,
    level       TEXT NOT NULL,
    parent_id   TEXT,
    name        TEXT NOT NULL,
    name_source TEXT NOT NULL,
    top_terms   TEXT NOT NULL DEFAULT '',
    size        INTEGER NOT NULL,
    PRIMARY KEY (version, node_id)
);
CREATE TABLE IF NOT EXISTS node_lineage (
    from_version TEXT,
    from_node    TEXT,
    to_version   TEXT NOT NULL,
    to_node      TEXT,
    kind         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS flags (
    id               INTEGER PRIMARY KEY,
    item_id          TEXT NOT NULL REFERENCES documents (id),
    taxonomy_version TEXT NOT NULL,
    disputed_node    TEXT,
    correct_node     TEXT,
    new_node_name    TEXT,
    who              TEXT NOT NULL,
    source           TEXT NOT NULL DEFAULT 'person',
    created_at       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS retag_queue (
    item_id    TEXT NOT NULL,
    flag_id    INTEGER NOT NULL REFERENCES flags (id),
    similarity REAL NOT NULL,
    queued_at  TEXT NOT NULL,
    done_at    TEXT,
    PRIMARY KEY (item_id, flag_id)
);
CREATE TABLE IF NOT EXISTS proposals (
    id               INTEGER PRIMARY KEY,
    taxonomy_version TEXT NOT NULL,
    kind             TEXT NOT NULL,
    nodes            TEXT NOT NULL,
    reason           TEXT NOT NULL,
    status           TEXT NOT NULL DEFAULT 'pending',
    applied_version  TEXT,
    created_at       TEXT NOT NULL
);
"""
_STAGE_4_TABLES = {"taxonomy_versions", "taxonomy_nodes", "node_lineage", "flags",
                   "retag_queue", "proposals"}  # fmt: skip
#: what version 5 adds: the product's releases, for questions such as "since the last release"
SCHEMA_5 = """
CREATE TABLE IF NOT EXISTS releases (
    version     TEXT PRIMARY KEY,
    released_on TEXT NOT NULL
);
"""
TAG_COLUMNS = ("target", "target_id", "rank", "theme", "category", "subcategory",
               "confidence_theme", "confidence_category", "confidence_subcategory", "cost",
               "seconds")  # fmt: skip
_PASSAGE_COLUMNS = ("id", "document_id", "channel", "channel_version", "position",
                    "first_segment", "last_segment", "speaker_role", "text", "tokens", "rules",
                    "duplicate_of")  # fmt: skip
_DOCUMENT_COLUMNS = ("id", "source_tool", "source_type", "origin_channel", "link", "customer",
                     "created_at", "fields")  # fmt: skip
_SEGMENT_COLUMNS = ("id", "document_id", "position", "speaker_role", "raw_text")


def connect(path: str | Path) -> sqlite3.Connection:
    """Return a connection with foreign keys checked. Close it when done."""
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def load(path: str | Path, documents: Iterable[dict], segments: Iterable[dict]) -> Path:
    """Write a new store at ``path``, replacing any file there, and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    with closing(connect(path)) as connection, connection:
        connection.executescript(SCHEMA + SCHEMA_2 + SCHEMA_3 + SCHEMA_4 + SCHEMA_5)
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        connection.executemany(
            f"INSERT INTO documents VALUES ({', '.join('?' * len(_DOCUMENT_COLUMNS))})",
            (
                [*(doc[key] for key in _DOCUMENT_COLUMNS[:-1]), json.dumps(doc["fields"])]
                for doc in documents
            ),
        )
        connection.executemany(
            f"INSERT INTO segments VALUES ({', '.join('?' * len(_SEGMENT_COLUMNS))})",
            ([segment[key] for key in _SEGMENT_COLUMNS] for segment in segments),
        )
    return path


def upgrade(path: str | Path) -> int:
    """Bring an older store up to :data:`SCHEMA_VERSION` in place, and return the version.

    Only tables are added; nothing in ``documents`` or ``segments`` changes.
    """
    with closing(connect(path)) as connection, connection:
        found = connection.execute("PRAGMA user_version").fetchone()[0]
        if found > SCHEMA_VERSION:
            raise ValueError(f"store version {found} is newer than this code ({SCHEMA_VERSION})")
        if found < 2:
            connection.executescript(SCHEMA_2)
        if found < 3:
            connection.executescript(SCHEMA_3)
        if found < 4:
            connection.executescript(SCHEMA_4)
        if found < 5:
            connection.executescript(SCHEMA_5)
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    return SCHEMA_VERSION


def add_passages(path: str | Path, passages: list[dict]) -> int:
    """Store passages, replacing any earlier ones from the same channel and version.

    Return how many were stored. The raw tables are not touched.
    """
    upgrade(path)
    runs = {(p["channel"], p["channel_version"]) for p in passages}
    with closing(connect(path)) as connection, connection:
        for channel, version in runs:
            connection.execute(
                "DELETE FROM passages WHERE channel = ? AND channel_version = ?",
                (channel, version),
            )
        connection.executemany(
            f"INSERT INTO passages VALUES ({', '.join('?' * len(_PASSAGE_COLUMNS))})",
            (
                [
                    *(p[key] for key in _PASSAGE_COLUMNS[:-2]),
                    json.dumps(p["rules"]),
                    p["duplicate_of"],
                ]
                for p in passages
            ),
        )
    return len(passages)


def add_marks(path: str | Path, marker: str, version: str, scores: dict[str, float]) -> int:
    """Store one marker's score per passage id, replacing its earlier scores for them."""
    upgrade(path)
    with closing(connect(path)) as connection, connection:
        connection.executemany(
            "INSERT OR REPLACE INTO signal_marks VALUES (?, ?, ?, ?)",
            ((key, marker, version, float(value)) for key, value in scores.items()),
        )
    return len(scores)


def query(path: str | Path, sql: str, params: Iterable = ()) -> pd.DataFrame:
    """Return the result of one read-only SQL query as a table."""
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        return pd.read_sql_query(sql, connection, params=list(params))


def schema_version(path: str | Path) -> int:
    """Return the schema version written in the store's ``user_version``."""
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute("PRAGMA user_version").fetchone()[0]


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def start_run(
    path: str | Path,
    channel: str,
    model: str,
    taxonomy_version: str,
    cleaning_channel: str,
    settings: dict | None = None,
) -> tuple[int, bool]:
    """Return the run id for these settings, and True when the run already existed.

    The same channel, model, taxonomy version, cleaning channel, and settings always
    find the same run, so a stopped run can go on where it left off.
    """
    upgrade(path)
    settings_text = json.dumps(settings or {}, sort_keys=True)
    parts = [channel, model, taxonomy_version, cleaning_channel, settings_text]
    key = hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]
    with closing(connect(path)) as connection, connection:
        found = connection.execute("SELECT id FROM runs WHERE key = ?", (key,)).fetchone()
        if found:
            return found[0], True
        cursor = connection.execute(
            "INSERT INTO runs (key, channel, model, taxonomy_version, cleaning_channel, "
            "settings, started_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (key, *parts, now()),
        )
        return cursor.lastrowid, False


def tagged(path: str | Path, run_id: int, target: str = "passage") -> set[str]:
    """Return the ids a run has already tagged."""
    with closing(connect(path)) as connection:
        rows = connection.execute(
            "SELECT DISTINCT target_id FROM tags WHERE run_id = ? AND target = ?", (run_id, target)
        )
        return {row[0] for row in rows}


def add_tags(path: str | Path, run_id: int, rows: Iterable[dict]) -> int:
    """Add tag rows to a run and return how many were added. Rows already there stay."""
    rows = list(rows)
    with closing(connect(path)) as connection, connection:
        before = connection.total_changes
        connection.executemany(
            f"INSERT OR IGNORE INTO tags (run_id, {', '.join(TAG_COLUMNS)}) "
            f"VALUES (?, {', '.join('?' * len(TAG_COLUMNS))})",
            ([run_id, *(row.get(column) for column in TAG_COLUMNS)] for row in rows),
        )
        return connection.total_changes - before


def finish_run(path: str | Path, run_id: int) -> None:
    """Record when a run last finished."""
    with closing(connect(path)) as connection, connection:
        connection.execute("UPDATE runs SET finished_at = ? WHERE id = ?", (now(), run_id))


def read_tags(path: str | Path, run_id: int, target: str = "passage") -> pd.DataFrame:
    """Return a run's tags on passages or items, one row per tag; a missing value is None."""
    tags = query(
        path,
        f"SELECT {', '.join(TAG_COLUMNS)} FROM tags WHERE run_id = ? AND target = ? "
        "ORDER BY target_id, rank",
        (run_id, target),
    )
    return tags.astype(object).where(tags.notna(), None)


def insert(path: str | Path, table: str, rows: Iterable[dict]) -> list[int]:
    """Add rows to one of the stage 4 tables and return their row ids."""
    if table not in _STAGE_4_TABLES:
        raise ValueError(f"{table!r} is not one of {sorted(_STAGE_4_TABLES)}")
    upgrade(path)
    ids = []
    with closing(connect(path)) as connection, connection:
        for row in rows:
            columns = list(row)
            cursor = connection.execute(
                f"INSERT INTO {table} ({', '.join(columns)}) "
                f"VALUES ({', '.join('?' * len(columns))})",
                [row[column] for column in columns],
            )
            ids.append(cursor.lastrowid)
    return ids


def execute(path: str | Path, sql: str, params: Iterable = ()) -> None:
    """Run one statement that changes the store, such as marking a proposal applied."""
    with closing(connect(path)) as connection, connection:
        connection.execute(sql, list(params))


def add_releases(path: str | Path, releases: Iterable[dict]) -> int:
    """Store the product's releases, replacing any stored before; return how many."""
    upgrade(path)
    rows = [(row["version"], row["released_on"]) for row in releases]
    with closing(connect(path)) as connection, connection:
        connection.execute("DELETE FROM releases")
        connection.executemany("INSERT INTO releases VALUES (?, ?)", rows)
    return len(rows)
