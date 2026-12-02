from __future__ import annotations

import pytest
import sqlite_vec

from rag import db, kb
from rag.embed import FakeEmbedder
from rag.errors import ConflictError, NotFoundError
from rag.ingest.pipeline import ingest_document
from tests.helpers import LOREM, make_encrypted_pdf, make_pdf

CARBON = (
    "# Carbon rules\n\n## Reporting\n\n" + (LOREM + " ") * 6 + "\n\n## Penalties\n\n"
    "A declarant who fails to surrender certificates on time pays a penalty per certificate. " * 4
).encode()
COOKING = (
    "# Cooking\n\n## Pasta\n\nBoil water, add salt, cook the pasta for ten minutes and drain it. "
    * 8
).encode()


def count(conn, sql, *args):
    return conn.execute(sql, args).fetchone()[0]


def vec_nearest(conn, version_id, embedder, query, k=3):
    q = sqlite_vec.serialize_float32(embedder.embed_query(query))
    return [
        r["rowid"]
        for r in conn.execute(
            f"SELECT rowid FROM {db.vec_table(version_id)} WHERE embedding MATCH ? AND k = ? "  # noqa: S608
            "ORDER BY distance",
            (q, k),
        )
    ]


@pytest.fixture
def kb_id(conn, embedder):
    return kb.create_kb(conn, "Test KB", "for tests", embedder)


def test_create_kb_makes_an_active_empty_version(conn, embedder, kb_id):
    info = kb.get_kb(conn, kb_id)
    assert info["active_version_id"] == info["versions"][0]["id"]
    assert info["versions"][0]["status"] == "ACTIVE"
    assert info["versions"][0]["embedding_model"] == embedder.model_id


def test_duplicate_kb_name_is_a_conflict(conn, embedder, kb_id):
    with pytest.raises(ConflictError, match="already exists"):
        kb.create_kb(conn, "Test KB", "", embedder)


def test_ingest_markdown_creates_chunks_keyword_and_vector_entries(conn, embedder, settings, kb_id):
    vid = kb.target_version(conn, kb_id)
    r = ingest_document(conn, vid, "carbon.md", CARBON, embedder, settings)
    assert r.status == "INDEXED"
    assert r.chunk_count >= 2
    n = count(conn, "SELECT COUNT(*) FROM chunks WHERE version_id = ?", vid)
    assert n == r.chunk_count
    assert count(conn, "SELECT COUNT(*) FROM chunks_fts WHERE version_id = ?", vid) == n
    assert count(conn, f"SELECT COUNT(*) FROM {db.vec_table(vid)}") == n  # noqa: S608
    paths = {x["section_path"] for x in conn.execute("SELECT section_path FROM chunks")}
    assert paths == {"Carbon rules > Reporting", "Carbon rules > Penalties"}


def test_keyword_search_uses_stemming_and_is_scoped_to_the_version(conn, embedder, settings, kb_id):
    vid = kb.target_version(conn, kb_id)
    ingest_document(conn, vid, "carbon.md", CARBON, embedder, settings)
    hits = conn.execute(
        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? AND version_id = ?",
        ("reporting AND verifier", vid),
    ).fetchall()
    assert hits  # "report" in the text matches "reporting" through stemming
    other = conn.execute(
        "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? AND version_id = ?",
        ("reporting", vid + 999),
    ).fetchall()
    assert other == []


def test_vector_search_finds_the_relevant_document(conn, embedder, settings, kb_id):
    vid = kb.target_version(conn, kb_id)
    ingest_document(conn, vid, "carbon.md", CARBON, embedder, settings)
    ingest_document(conn, vid, "cooking.md", COOKING, embedder, settings)
    top = vec_nearest(conn, vid, embedder, "how long should I cook the pasta", k=1)[0]
    doc = conn.execute(
        "SELECT d.filename FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ?",
        (top,),
    ).fetchone()
    assert doc["filename"] == "cooking.md"


def test_pdf_chunks_carry_page_numbers(conn, embedder, settings, kb_id):
    vid = kb.target_version(conn, kb_id)
    pdf = make_pdf(
        [[("Article 1", 14, True), ("Scope", 12, True), (LOREM, 11, False)], [(LOREM, 11, False)]]
    )
    r = ingest_document(conn, vid, "reg.pdf", pdf, embedder, settings)
    assert r.status == "INDEXED"
    assert r.page_count == 2
    row = conn.execute("SELECT section_path, page_start, page_end FROM chunks").fetchone()
    assert row["section_path"] == "Article 1: Scope"
    assert (row["page_start"], row["page_end"]) == (1, 2)


def test_duplicate_upload_is_detected_not_reindexed(conn, embedder, settings, kb_id):
    vid = kb.target_version(conn, kb_id)
    first = ingest_document(conn, vid, "a.md", CARBON, embedder, settings)
    again = ingest_document(conn, vid, "renamed.md", CARBON, embedder, settings)
    assert again.status == "DUPLICATE"
    assert again.document_id == first.document_id
    assert count(conn, "SELECT COUNT(*) FROM documents") == 1


def test_rejected_files_are_recorded_and_can_be_retried(conn, embedder, settings, kb_id):
    vid = kb.target_version(conn, kb_id)
    locked = make_encrypted_pdf()  # encryption is salted: reuse the same bytes for the retry
    r = ingest_document(conn, vid, "locked.pdf", locked, embedder, settings)
    assert r.status == "REJECTED"
    assert "password" in (r.reason or "").lower()
    row = conn.execute("SELECT status, reject_reason FROM documents").fetchone()
    assert row["status"] == "REJECTED"
    # uploading the same bytes again replaces the rejected record instead of failing
    again = ingest_document(conn, vid, "locked.pdf", locked, embedder, settings)
    assert again.status == "REJECTED"
    assert count(conn, "SELECT COUNT(*) FROM documents") == 1


def test_invalid_files_store_nothing(conn, embedder, settings, kb_id):
    vid = kb.target_version(conn, kb_id)
    r = ingest_document(conn, vid, "x.exe", b"MZ" * 100, embedder, settings)
    assert r.status == "REJECTED"
    assert count(conn, "SELECT COUNT(*) FROM documents") == 0


def test_text_free_pdf_is_rejected_with_a_helpful_reason(conn, embedder, settings, kb_id):
    from tests.helpers import make_image_only_pdf

    vid = kb.target_version(conn, kb_id)
    r = ingest_document(conn, vid, "scan.pdf", make_image_only_pdf(), embedder, settings)
    assert r.status == "REJECTED"
    assert "OCR" in (r.reason or "")


def test_embedding_model_mismatch_is_refused(conn, embedder, settings, kb_id):
    class Other(FakeEmbedder):
        model_id = "some-other-model"

    vid = kb.target_version(conn, kb_id)
    with pytest.raises(ConflictError, match="different embedding model"):
        ingest_document(conn, vid, "a.md", CARBON, Other(), settings)


def test_hard_delete_removes_text_from_every_index_and_the_file(conn, embedder, settings, kb_id):
    vid = kb.target_version(conn, kb_id)
    r = ingest_document(conn, vid, "carbon.md", CARBON, embedder, settings)
    stored = conn.execute("SELECT stored_path FROM documents").fetchone()["stored_path"]
    from pathlib import Path

    assert Path(stored).exists()
    kb.delete_document(conn, r.document_id)
    assert count(conn, "SELECT COUNT(*) FROM chunks") == 0
    assert count(conn, "SELECT COUNT(*) FROM chunks_fts") == 0
    assert count(conn, f"SELECT COUNT(*) FROM {db.vec_table(vid)}") == 0  # noqa: S608
    assert not Path(stored).exists()
    # and the deleted text can no longer be retrieved by either search method
    assert (
        conn.execute("SELECT 1 FROM chunks_fts WHERE chunks_fts MATCH 'verifier'").fetchone()
        is None
    )
    assert vec_nearest(conn, vid, embedder, "verifier report") == []


def test_replacement_flow_swaps_knowledge_atomically(conn, embedder, settings, kb_id):
    v1 = kb.target_version(conn, kb_id)
    ingest_document(conn, v1, "carbon.md", CARBON, embedder, settings)

    v2 = kb.start_replacement(conn, kb_id, embedder)
    assert kb.target_version(conn, kb_id) == v2  # uploads now go to the new version
    ingest_document(conn, v2, "cooking.md", COOKING, embedder, settings)

    # while building, the active version is untouched and still answers
    assert kb.get_kb(conn, kb_id)["active_version_id"] == v1
    assert count(conn, "SELECT COUNT(*) FROM chunks WHERE version_id = ?", v1) > 0

    kb.activate_version(conn, v2)
    info = kb.get_kb(conn, kb_id)
    assert info["active_version_id"] == v2
    status = {v["id"]: v["status"] for v in info["versions"]}
    assert status == {v1: "RETIRED", v2: "ACTIVE"}

    # purge the retired version: all of its data and its vector table are gone
    assert kb.purge_retired(conn, kb_id, settings.files_dir, keep=0) == 1
    assert count(conn, "SELECT COUNT(*) FROM chunks WHERE version_id = ?", v1) == 0
    assert count(conn, "SELECT COUNT(*) FROM chunks_fts WHERE version_id = ?", v1) == 0
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert db.vec_table(v1) not in tables
    assert db.vec_table(v2) in tables


def test_purge_keeps_the_newest_retired_version_for_rollback(conn, embedder, settings, kb_id):
    for name in (CARBON, COOKING, CARBON + b"\n\nextra paragraph about something else entirely."):
        v = kb.start_replacement(conn, kb_id, embedder)
        ingest_document(conn, v, "doc.md", name, embedder, settings)
        kb.activate_version(conn, v)
    retired = [v for v in kb.get_kb(conn, kb_id)["versions"] if v["status"] == "RETIRED"]
    assert len(retired) == 3
    assert kb.purge_retired(conn, kb_id, settings.files_dir, keep=1) == 2


def test_cannot_activate_an_empty_version_or_start_two_replacements(conn, embedder, kb_id):
    v2 = kb.start_replacement(conn, kb_id, embedder)
    with pytest.raises(ConflictError, match="no indexed content"):
        kb.activate_version(conn, v2)
    with pytest.raises(ConflictError, match="already being built"):
        kb.start_replacement(conn, kb_id, embedder)


def test_discard_removes_a_building_version_only(conn, embedder, settings, kb_id):
    active = kb.target_version(conn, kb_id)
    v2 = kb.start_replacement(conn, kb_id, embedder)
    ingest_document(conn, v2, "c.md", COOKING, embedder, settings)
    kb.discard_version(conn, v2, settings.files_dir)
    assert count(conn, "SELECT COUNT(*) FROM chunks WHERE version_id = ?", v2) == 0
    with pytest.raises(ConflictError):
        kb.discard_version(conn, active, settings.files_dir)


def test_retired_versions_are_read_only(conn, embedder, settings, kb_id):
    v1 = kb.target_version(conn, kb_id)
    v2 = kb.start_replacement(conn, kb_id, embedder)
    ingest_document(conn, v2, "c.md", COOKING, embedder, settings)
    kb.activate_version(conn, v2)
    with pytest.raises(ConflictError, match="retired"):
        ingest_document(conn, v1, "a.md", CARBON, embedder, settings)


def test_delete_kb_removes_everything(conn, embedder, settings, kb_id):
    v = kb.target_version(conn, kb_id)
    ingest_document(conn, v, "carbon.md", CARBON, embedder, settings)
    kb.delete_kb(conn, kb_id, settings.files_dir)
    for table in ("knowledge_bases", "kb_versions", "documents", "chunks", "chunks_fts"):
        assert count(conn, f"SELECT COUNT(*) FROM {table}") == 0  # noqa: S608
    with pytest.raises(NotFoundError):
        kb.get_kb(conn, kb_id)
