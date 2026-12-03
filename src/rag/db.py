"""SQLite storage: documents and chunks, a keyword index (FTS5) and a vector index (sqlite-vec).

Knowledge bases are versioned. Each version has its own vector table (`vec_<version_id>`) because
a vector table has a fixed dimension and a version is tied to one embedding model.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import sqlite_vec

SCHEMA_VERSION = 2

_DDL = """
CREATE TABLE IF NOT EXISTS schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS knowledge_bases (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE,
  description TEXT NOT NULL DEFAULT '',
  active_version_id INTEGER,
  settings_json TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE TABLE IF NOT EXISTS kb_versions (
  id INTEGER PRIMARY KEY,
  kb_id INTEGER NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
  number INTEGER NOT NULL,
  status TEXT NOT NULL CHECK (status IN ('BUILDING','ACTIVE','RETIRED')),
  embedding_model TEXT NOT NULL,
  embedding_dim INTEGER NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  activated_at TEXT,
  UNIQUE (kb_id, number)
);

CREATE TABLE IF NOT EXISTS documents (
  id INTEGER PRIMARY KEY,
  version_id INTEGER NOT NULL REFERENCES kb_versions(id) ON DELETE CASCADE,
  filename TEXT NOT NULL,
  title TEXT NOT NULL,
  sha256 TEXT NOT NULL,
  kind TEXT NOT NULL,
  page_count INTEGER,
  status TEXT NOT NULL CHECK (status IN ('INDEXED','REJECTED')),
  reject_reason TEXT,
  stored_path TEXT,
  warnings_json TEXT NOT NULL DEFAULT '[]',
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  UNIQUE (version_id, sha256)
);

CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY,
  document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  version_id INTEGER NOT NULL,
  ordinal INTEGER NOT NULL,
  text TEXT NOT NULL,
  section_path TEXT NOT NULL DEFAULT '',
  page_start INTEGER,
  page_end INTEGER,
  token_count INTEGER NOT NULL,
  content_sha256 TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_chunks_version ON chunks(version_id);

-- Verified answers, keyed by a hash of (question, knowledge-base version, model, settings). The
-- question text itself is never stored. A new version means new keys, so old answers cannot leak.
CREATE TABLE IF NOT EXISTS answer_cache (
  key TEXT PRIMARY KEY,
  version_id INTEGER NOT NULL,
  answer_json TEXT NOT NULL,
  created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX IF NOT EXISTS idx_cache_version ON answer_cache(version_id);

-- Keyword index. rowid = chunks.id. Porter stemming so "reports" matches "reporting".
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  text, section_path, version_id UNINDEXED,
  tokenize = 'porter unicode61 remove_diacritics 2'
);
"""


def vec_table(version_id: int) -> str:
    """Name of a version's vector table. The id is an int we generated, never user input."""
    return f"vec_{int(version_id)}"


def connect(path: Path | str) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    conn.execute("PRAGMA foreign_keys = ON")
    if str(path) != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    conn.executescript(_DDL)
    conn.execute(
        "INSERT INTO schema_meta(key, value) VALUES ('schema_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(SCHEMA_VERSION),),
    )
    conn.commit()


def open_db(path: Path | str) -> sqlite3.Connection:
    conn = connect(path)
    migrate(conn)
    return conn


def create_vec_table(conn: sqlite3.Connection, version_id: int, dim: int) -> None:
    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS {vec_table(version_id)} "
        f"USING vec0(embedding float[{int(dim)}] distance_metric=cosine)"
    )


def drop_vec_table(conn: sqlite3.Connection, version_id: int) -> None:
    conn.execute(f"DROP TABLE IF EXISTS {vec_table(version_id)}")
