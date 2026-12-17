"""Knowledge bases and their versions.

A knowledge base owns documents through versions. Replacing the documents means building a new
BUILDING version beside the ACTIVE one and switching atomically, so a half-built index is never
searched. Deleting is a hard delete: files, chunks, keyword entries and vectors all go.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

from rag import cache, db
from rag.embed import Embedder
from rag.errors import ConflictError, NotFoundError
from rag.glossary import mine_acronyms, validate_entries


def _row(conn: sqlite3.Connection, sql: str, args: tuple = ()) -> sqlite3.Row:
    row = conn.execute(sql, args).fetchone()
    if row is None:
        raise NotFoundError("Not found.")
    return row


def _new_version(conn: sqlite3.Connection, kb_id: int, embedder: Embedder, status: str) -> int:
    number = conn.execute(
        "SELECT COALESCE(MAX(number), 0) + 1 FROM kb_versions WHERE kb_id = ?", (kb_id,)
    ).fetchone()[0]
    cur = conn.execute(
        "INSERT INTO kb_versions(kb_id, number, status, embedding_model, embedding_dim, activated_at) "
        "VALUES (?, ?, ?, ?, ?, CASE WHEN ? = 'ACTIVE' THEN strftime('%Y-%m-%dT%H:%M:%fZ','now') END)",
        (kb_id, number, status, embedder.model_id, embedder.dim, status),
    )
    version_id = int(cur.lastrowid or 0)
    db.create_vec_table(conn, version_id, embedder.dim)
    return version_id


def create_kb(conn: sqlite3.Connection, name: str, description: str, embedder: Embedder) -> int:
    name = name.strip()
    if not name:
        raise ConflictError("A knowledge base needs a name.")
    if conn.execute("SELECT 1 FROM knowledge_bases WHERE name = ?", (name,)).fetchone():
        raise ConflictError("A knowledge base with this name already exists.")
    with conn:
        cur = conn.execute(
            "INSERT INTO knowledge_bases(name, description) VALUES (?, ?)",
            (name, description.strip()),
        )
        kb_id = int(cur.lastrowid or 0)
        version_id = _new_version(conn, kb_id, embedder, "ACTIVE")
        conn.execute(
            "UPDATE knowledge_bases SET active_version_id = ? WHERE id = ?", (version_id, kb_id)
        )
    return kb_id


def get_kb(conn: sqlite3.Connection, kb_id: int) -> dict:
    kb = _row(conn, "SELECT * FROM knowledge_bases WHERE id = ?", (kb_id,))
    versions = conn.execute(
        "SELECT v.*, "
        "(SELECT COUNT(*) FROM documents d WHERE d.version_id = v.id AND d.status = 'INDEXED') AS documents, "
        "(SELECT COUNT(*) FROM chunks c WHERE c.version_id = v.id) AS chunks "
        "FROM kb_versions v WHERE v.kb_id = ? ORDER BY v.number DESC",
        (kb_id,),
    ).fetchall()
    return {**dict(kb), "versions": [dict(v) for v in versions]}


def list_kbs(conn: sqlite3.Connection) -> list[dict]:
    ids = [r["id"] for r in conn.execute("SELECT id FROM knowledge_bases ORDER BY name")]
    return [get_kb(conn, i) for i in ids]


def building_version_id(conn: sqlite3.Connection, kb_id: int) -> int | None:
    row = conn.execute(
        "SELECT id FROM kb_versions WHERE kb_id = ? AND status = 'BUILDING'", (kb_id,)
    ).fetchone()
    return int(row["id"]) if row else None


def target_version(conn: sqlite3.Connection, kb_id: int) -> int:
    """Where new uploads go: the version being built if there is one, otherwise the active one."""
    building = building_version_id(conn, kb_id)
    if building is not None:
        return building
    kb = _row(conn, "SELECT active_version_id FROM knowledge_bases WHERE id = ?", (kb_id,))
    return int(kb["active_version_id"])


def start_replacement(conn: sqlite3.Connection, kb_id: int, embedder: Embedder) -> int:
    _row(conn, "SELECT id FROM knowledge_bases WHERE id = ?", (kb_id,))
    if building_version_id(conn, kb_id) is not None:
        raise ConflictError("A new version is already being built. Activate or discard it first.")
    with conn:
        return _new_version(conn, kb_id, embedder, "BUILDING")


def activate_version(conn: sqlite3.Connection, version_id: int) -> None:
    v = _row(conn, "SELECT * FROM kb_versions WHERE id = ?", (version_id,))
    if v["status"] != "BUILDING":
        raise ConflictError("Only a version that is being built can be activated.")
    indexed = conn.execute(
        "SELECT COUNT(*) FROM chunks WHERE version_id = ?", (version_id,)
    ).fetchone()[0]
    if indexed == 0:
        raise ConflictError("This version has no indexed content yet.")
    with conn:  # one transaction: readers see the old version or the new one, never a mix
        conn.execute(
            "UPDATE kb_versions SET status = 'RETIRED' WHERE kb_id = ? AND status = 'ACTIVE'",
            (v["kb_id"],),
        )
        conn.execute(
            "UPDATE kb_versions SET status = 'ACTIVE', "
            "activated_at = strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id = ?",
            (version_id,),
        )
        conn.execute(
            "UPDATE knowledge_bases SET active_version_id = ? WHERE id = ?",
            (version_id, v["kb_id"]),
        )
    refresh_auto_glossary(conn, v["kb_id"])  # the glossary follows the data


def _remove_version(conn: sqlite3.Connection, version_id: int, files_dir: Path) -> None:
    conn.execute("DELETE FROM chunks_fts WHERE version_id = ?", (version_id,))
    conn.execute("DELETE FROM answer_cache WHERE version_id = ?", (version_id,))
    db.drop_vec_table(conn, version_id)
    conn.execute(
        "DELETE FROM kb_versions WHERE id = ?", (version_id,)
    )  # cascades documents, chunks
    shutil.rmtree(files_dir / str(version_id), ignore_errors=True)


def discard_version(conn: sqlite3.Connection, version_id: int, files_dir: Path) -> None:
    v = _row(conn, "SELECT status FROM kb_versions WHERE id = ?", (version_id,))
    if v["status"] != "BUILDING":
        raise ConflictError("Only a version that is being built can be discarded.")
    with conn:
        _remove_version(conn, version_id, files_dir)


def purge_retired(conn: sqlite3.Connection, kb_id: int, files_dir: Path, keep: int = 1) -> int:
    """Delete old retired versions, keeping the newest `keep` so a switch can be undone."""
    rows = conn.execute(
        "SELECT id FROM kb_versions WHERE kb_id = ? AND status = 'RETIRED' ORDER BY number DESC",
        (kb_id,),
    ).fetchall()
    doomed = [r["id"] for r in rows[keep:]]
    with conn:
        for vid in doomed:
            _remove_version(conn, vid, files_dir)
    return len(doomed)


def delete_kb(conn: sqlite3.Connection, kb_id: int, files_dir: Path) -> None:
    _row(conn, "SELECT id FROM knowledge_bases WHERE id = ?", (kb_id,))
    ids = [r["id"] for r in conn.execute("SELECT id FROM kb_versions WHERE kb_id = ?", (kb_id,))]
    with conn:
        for vid in ids:
            _remove_version(conn, vid, files_dir)
        conn.execute("DELETE FROM knowledge_bases WHERE id = ?", (kb_id,))


def delete_document(conn: sqlite3.Connection, document_id: int) -> None:
    """Hard delete: the file, the chunks, their keyword entries and their vectors."""
    doc = _row(conn, "SELECT * FROM documents WHERE id = ?", (document_id,))
    chunk_ids = [
        r["id"] for r in conn.execute("SELECT id FROM chunks WHERE document_id = ?", (document_id,))
    ]
    with conn:
        for cid in chunk_ids:
            conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (cid,))
            conn.execute(f"DELETE FROM {db.vec_table(doc['version_id'])} WHERE rowid = ?", (cid,))  # noqa: S608
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
    cache.clear_version(conn, doc["version_id"])  # a cached answer may still quote this document
    if doc["stored_path"]:
        Path(doc["stored_path"]).unlink(missing_ok=True)


def list_documents(conn: sqlite3.Connection, version_id: int) -> list[dict]:
    rows = conn.execute(
        "SELECT d.*, (SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id) AS chunk_count "
        "FROM documents d WHERE d.version_id = ? ORDER BY d.created_at, d.id",
        (version_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def active_version(conn: sqlite3.Connection, kb_id: int) -> sqlite3.Row:
    """The version that answers questions: the active one, never one still being built."""
    return _row(
        conn,
        "SELECT v.* FROM kb_versions v JOIN knowledge_bases k ON k.active_version_id = v.id "
        "WHERE k.id = ?",
        (kb_id,),
    )


def _settings(conn: sqlite3.Connection, kb_id: int) -> dict:
    row = _row(conn, "SELECT settings_json FROM knowledge_bases WHERE id = ?", (kb_id,))
    return json.loads(row["settings_json"] or "{}")


def _save_settings(conn: sqlite3.Connection, kb_id: int, settings: dict) -> None:
    with conn:
        conn.execute(
            "UPDATE knowledge_bases SET settings_json = ? WHERE id = ?",
            (json.dumps(settings), kb_id),
        )


def get_glossary(conn: sqlite3.Connection, kb_id: int) -> dict[str, str]:
    """Mined abbreviations, with manual entries on top (manual wins)."""
    s = _settings(conn, kb_id)
    return {**s.get("glossary_auto", {}), **s.get("glossary_manual", {})}


def get_glossary_parts(conn: sqlite3.Connection, kb_id: int) -> dict[str, dict[str, str]]:
    s = _settings(conn, kb_id)
    return {"auto": s.get("glossary_auto", {}), "manual": s.get("glossary_manual", {})}


def set_manual_glossary(conn: sqlite3.Connection, kb_id: int, entries: dict[str, str]) -> None:
    try:
        clean = validate_entries(entries)
    except ValueError as exc:
        raise ConflictError(str(exc)) from exc
    s = _settings(conn, kb_id)
    s["glossary_manual"] = clean
    _save_settings(conn, kb_id, s)


def refresh_auto_glossary(conn: sqlite3.Connection, kb_id: int) -> dict[str, str]:
    """Re-mine abbreviations from the active version's text, so the glossary follows the data."""
    version = active_version(conn, kb_id)
    texts = [
        r["text"]
        for r in conn.execute("SELECT text FROM chunks WHERE version_id = ?", (version["id"],))
    ]
    mined = mine_acronyms(texts)
    s = _settings(conn, kb_id)
    s["glossary_auto"] = mined
    _save_settings(conn, kb_id, s)
    return mined


def get_gate_thresholds(conn: sqlite3.Connection, kb_id: int) -> dict[str, float]:
    """Per-knowledge-base evidence-gate thresholds, if calibrated: {"rerank": x, "vector": y}."""
    return dict(_settings(conn, kb_id).get("gate", {}))


def set_gate_thresholds(conn: sqlite3.Connection, kb_id: int, thresholds: dict[str, float]) -> None:
    clean = {k: float(v) for k, v in thresholds.items() if k in ("rerank", "vector")}
    s = _settings(conn, kb_id)
    s["gate"] = {**s.get("gate", {}), **clean}
    _save_settings(conn, kb_id, s)
