"""Keep the documents and segments in one SQLite file, through the standard library.

Part of the feedback context experiment, a work in progress: the schema may change
without notice. ``PRAGMA user_version`` holds :data:`SCHEMA_VERSION`, so a later version
of this module can tell an old file apart and add to it.

Only two tables exist so far. Later stages are meant to add their own tables that point
at these by id (cleaned text, taxonomy versions, tags, runs, and flags), so these two
are not rewritten. ``fields`` is JSON text, so each tool keeps its own fields without a
column for every one.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

import pandas as pd

SCHEMA_VERSION = 1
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
        connection.executescript(SCHEMA)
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


def query(path: str | Path, sql: str, params: Iterable = ()) -> pd.DataFrame:
    """Return the result of one read-only SQL query as a table."""
    uri = f"{Path(path).resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        return pd.read_sql_query(sql, connection, params=list(params))


def schema_version(path: str | Path) -> int:
    """Return the schema version written in the store's ``user_version``."""
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute("PRAGMA user_version").fetchone()[0]
