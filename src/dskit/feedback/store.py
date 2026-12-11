"""Keep the documents and segments in one SQLite file, through the standard library.

Part of the feedback context experiment, a work in progress: the schema may change
without notice. ``PRAGMA user_version`` holds :data:`SCHEMA_VERSION`, so a later version
of this module can tell an old file apart and add to it.

``documents`` and ``segments`` hold what the readers returned, and nothing later
rewrites them: ``raw_text`` stays exactly as exported. Version 2 adds two tables that
point at them by id. ``passages`` holds cleaned text, one set per cleaning channel and
version, so cleaning can be rerun and compared. ``signal_marks`` holds each marker's
score per passage. Later stages are meant to add their own tables the same way
(taxonomy versions, tags, runs, and flags). ``fields`` and ``rules`` are JSON text.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = 2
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
        connection.executescript(SCHEMA + SCHEMA_2)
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
