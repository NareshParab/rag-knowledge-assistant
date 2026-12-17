"""A small answer cache. Repeated questions (a demo, a refresh) cost no tokens and no wait.

Keys are hashes that include the knowledge-base *version*, so swapping the documents makes every
old key unreachable, and deleting a version deletes its entries. The question text is not stored.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3


def make_key(*parts: object) -> str:
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).hexdigest()


def cache_get(conn: sqlite3.Connection, key: str, ttl_days: int) -> dict | None:
    if ttl_days <= 0:
        return None
    row = conn.execute(
        "SELECT answer_json FROM answer_cache WHERE key = ? "
        "AND created_at >= strftime('%Y-%m-%dT%H:%M:%fZ', 'now', ?)",
        (key, f"-{int(ttl_days)} days"),
    ).fetchone()
    return json.loads(row["answer_json"]) if row else None


def cache_put(conn: sqlite3.Connection, key: str, version_id: int, answer: dict) -> None:
    with conn:
        conn.execute(
            "INSERT INTO answer_cache(key, version_id, answer_json) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET answer_json = excluded.answer_json, "
            "created_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')",
            (key, version_id, json.dumps(answer)),
        )


def clear_version(conn: sqlite3.Connection, version_id: int) -> None:
    """Forget every cached answer for a version. Call it whenever the version's documents change:
    an answer cached before an upload is stale, and one cached before a delete may still quote
    the deleted document."""
    with conn:
        conn.execute("DELETE FROM answer_cache WHERE version_id = ?", (version_id,))
