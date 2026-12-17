"""Ingest one uploaded file into a knowledge-base version."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import sqlite_vec

from rag import cache, db
from rag.config import Settings
from rag.embed import Embedder
from rag.errors import ConflictError, NotFoundError, RejectedFileError
from rag.ingest.chunk import chunk_document
from rag.ingest.parse import parse_document
from rag.ingest.validate import ValidatedFile, sanitize_filename, validate_upload

EMBED_BATCH = 32


@dataclass
class IngestResult:
    status: str  # INDEXED | REJECTED | DUPLICATE
    filename: str
    document_id: int | None = None
    title: str = ""
    chunk_count: int = 0
    page_count: int | None = None
    reason: str | None = None
    warnings: list[str] = field(default_factory=list)


def _embedding_text(title: str, section_path: str, text: str) -> str:
    head = " > ".join(p for p in (title, section_path) if p)
    return f"{head}\n{text}" if head else text


def _record_rejection(
    conn: sqlite3.Connection, version_id: int, filename: str, sha: str, kind: str, reason: str
) -> IngestResult:
    with conn:
        cur = conn.execute(
            "INSERT INTO documents(version_id, filename, title, sha256, kind, status, reject_reason) "
            "VALUES (?, ?, ?, ?, ?, 'REJECTED', ?)",
            (version_id, filename, filename, sha, kind, reason),
        )
    return IngestResult("REJECTED", filename, int(cur.lastrowid or 0), filename, reason=reason)


def ingest_document(
    conn: sqlite3.Connection,
    version_id: int,
    filename: str | None,
    data: bytes,
    embedder: Embedder,
    settings: Settings,
) -> IngestResult:
    version = conn.execute("SELECT * FROM kb_versions WHERE id = ?", (version_id,)).fetchone()
    if version is None:
        raise NotFoundError("Version not found.")
    if version["status"] == "RETIRED":
        raise ConflictError("A retired version cannot be changed.")
    if version["embedding_model"] != embedder.model_id or version["embedding_dim"] != embedder.dim:
        raise ConflictError("This version was built with a different embedding model.")

    safe_name = sanitize_filename(filename)
    try:
        vf: ValidatedFile = validate_upload(filename, data, settings)
    except RejectedFileError as exc:
        # Not even a valid candidate (wrong type, empty, too big): report, store nothing.
        return IngestResult("REJECTED", safe_name, reason=exc.reason)

    existing = conn.execute(
        "SELECT id, status FROM documents WHERE version_id = ? AND sha256 = ?",
        (version_id, vf.sha256),
    ).fetchone()
    if existing is not None:
        if existing["status"] == "INDEXED":
            return IngestResult("DUPLICATE", vf.filename, existing["id"], reason="Already indexed.")
        with conn:  # a previously rejected copy: allow a retry
            conn.execute("DELETE FROM documents WHERE id = ?", (existing["id"],))

    try:
        parsed = parse_document(vf.kind, data, vf.filename)
    except RejectedFileError as exc:
        return _record_rejection(conn, version_id, vf.filename, vf.sha256, vf.kind, exc.reason)

    chunks = chunk_document(
        parsed,
        target_tokens=settings.chunk_target_tokens,
        max_tokens=settings.chunk_max_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
        min_tokens=settings.chunk_min_tokens,
    )
    if not chunks:
        reason = "No readable text was found. Scanned PDFs need OCR, which is not supported yet."
        return _record_rejection(conn, version_id, vf.filename, vf.sha256, vf.kind, reason)

    # Embed first (slow, no database lock held), then write everything in one transaction.
    texts = [_embedding_text(parsed.title, c.section_path, c.text) for c in chunks]
    vectors: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH):
        vectors.extend(embedder.embed_documents(texts[i : i + EMBED_BATCH]))

    stored = settings.files_dir / str(version_id) / f"{vf.sha256}.{vf.kind}"
    stored.parent.mkdir(parents=True, exist_ok=True)
    stored.write_bytes(data)
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO documents(version_id, filename, title, sha256, kind, page_count, status, "
                "stored_path, warnings_json) VALUES (?, ?, ?, ?, ?, ?, 'INDEXED', ?, ?)",
                (
                    version_id,
                    vf.filename,
                    parsed.title,
                    vf.sha256,
                    vf.kind,
                    parsed.page_count,
                    str(stored),
                    json.dumps(parsed.warnings),
                ),
            )
            doc_id = int(cur.lastrowid or 0)
            for c, vec in zip(chunks, vectors, strict=True):
                ccur = conn.execute(
                    "INSERT INTO chunks(document_id, version_id, ordinal, text, section_path, page_start, "
                    "page_end, token_count, content_sha256) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        doc_id,
                        version_id,
                        c.ordinal,
                        c.text,
                        c.section_path,
                        c.page_start,
                        c.page_end,
                        c.token_count,
                        c.sha256,
                    ),
                )
                cid = int(ccur.lastrowid or 0)
                conn.execute(
                    "INSERT INTO chunks_fts(rowid, text, section_path, version_id) VALUES (?, ?, ?, ?)",
                    (
                        cid,
                        c.text,
                        _embedding_text(parsed.title, c.section_path, "").strip(),
                        version_id,
                    ),
                )
                conn.execute(
                    f"INSERT INTO {db.vec_table(version_id)}(rowid, embedding) VALUES (?, ?)",  # noqa: S608
                    (cid, sqlite_vec.serialize_float32(vec)),
                )
    except Exception:
        Path(stored).unlink(missing_ok=True)
        raise

    cache.clear_version(conn, version_id)  # earlier answers were made without this document
    return IngestResult(
        "INDEXED",
        vf.filename,
        doc_id,
        parsed.title,
        len(chunks),
        parsed.page_count,
        warnings=parsed.warnings,
    )
