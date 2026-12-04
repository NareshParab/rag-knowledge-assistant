from __future__ import annotations

from pathlib import Path

import pytest

from rag import kb
from rag.errors import ConflictError
from rag.evaluation.retrieval import build_index
from rag.ingest.pipeline import ingest_document
from rag.retrieve import (
    fts_query,
    keyword_search,
    rrf,
    search_kb,
    search_version,
    vector_search,
)

CORPUS = Path(__file__).parent.parent / "eval" / "sample_corpus"


@pytest.fixture
def index(settings, embedder):
    conn, version_id = build_index(CORPUS, embedder, settings)
    yield conn, version_id
    conn.close()


def chunk_text(conn, chunk_id):
    return conn.execute("SELECT text FROM chunks WHERE id = ?", (chunk_id,)).fetchone()["text"]


# ------------------------------------------------------------ query building


def test_fts_query_keeps_only_safe_terms():
    assert fts_query("What is the penalty for late filing?") == '"penalty" OR "late" OR "filing"'
    assert fts_query("Form HX-7") == '"form" OR "hx" OR "7"'
    assert fts_query("the of and") is None
    assert fts_query("") is None
    assert fts_query("fee fee FEE") == '"fee"'


@pytest.mark.parametrize(
    "hostile",
    [
        '"foo" OR NEAR(bar baz) AND* qux:',
        "text:secret OR version_id:1",
        "a) OR (b",
        "'; DROP TABLE chunks;--",
    ],
)
def test_hostile_queries_cannot_inject_fts_syntax(index, hostile):
    q = fts_query(hostile)
    if q:
        assert all(ch.isalnum() or ch in ' "' for ch in q.replace(" OR ", " "))
    conn, vid = index
    keyword_search(conn, vid, hostile, 5)  # must not raise


# ------------------------------------------------------------------- fusion


def test_rrf_scores_and_order():
    scores = rrf([[1, 2, 3], [2, 3, 4]], k=60)
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[1] == pytest.approx(1 / 61)
    assert max(scores, key=scores.get) == 2  # found by both lists beats a first place in one


def test_rrf_weights():
    scores = rrf([[1], [2]], k=60, weights=[2.0, 1.0])
    assert scores[1] == pytest.approx(2 / 61) and scores[2] == pytest.approx(1 / 61)


# ----------------------------------------------------------------- searching


def test_keyword_search_finds_exact_form_codes(index):
    conn, vid = index
    hits = keyword_search(conn, vid, "Form HX-7", 5)
    assert "Form HX-7" in chunk_text(conn, hits[0][0])


def test_keyword_search_uses_stemming(index):
    conn, vid = index
    hits = keyword_search(conn, vid, "appealing decisions", 3)
    assert any("appeal" in chunk_text(conn, c).lower() for c, _ in hits)


def test_vector_search_is_sorted_by_similarity(index, embedder):
    conn, vid = index
    hits = vector_search(
        conn, vid, embedder, "supporting records bunker delivery notes calibration certificates", 5
    )
    sims = [s for _, s in hits]
    assert sims == sorted(sims, reverse=True) and len(hits) == 5
    assert "seven years" in chunk_text(conn, hits[0][0])


def test_hybrid_reports_per_stage_ranks_and_a_trace(index, embedder):
    conn, vid = index
    res = search_version(conn, vid, embedder, "What is the weekly late penalty?", top_k=3)
    top = res.hits[0]
    assert "250 euro" in top.text
    assert top.keyword_rank is not None and top.vector_rank is not None
    assert top.vector_similarity is not None and top.keyword_score is not None
    assert res.trace["mode"] == "hybrid"
    assert res.trace["fts_query"] == '"weekly" OR "late" OR "penalty"'
    assert {"keyword_ms", "vector_ms", "total_ms"} <= set(res.trace["timings_ms"])
    assert [h.score for h in res.hits] == sorted((h.score for h in res.hits), reverse=True)


def test_single_stage_modes_leave_the_other_stage_empty(index, embedder):
    conn, vid = index
    kw = search_version(conn, vid, embedder, "Form AC-3", mode="keyword", top_k=3)
    assert all(h.vector_rank is None for h in kw.hits) and kw.hits[0].keyword_rank == 1
    vc = search_version(conn, vid, embedder, "Form AC-3", mode="vector", top_k=3)
    assert all(h.keyword_rank is None for h in vc.hits) and vc.trace["fts_query"] is None


def test_top_k_is_respected(index, embedder):
    conn, vid = index
    assert len(search_version(conn, vid, embedder, "report", top_k=2).hits) == 2


def test_blank_and_stopword_only_queries_return_nothing_for_keyword(index, embedder):
    conn, vid = index
    assert search_version(conn, vid, embedder, "   ", mode="keyword").hits == []
    assert search_version(conn, vid, embedder, "the of and", mode="keyword").hits == []
    assert search_version(conn, vid, embedder, "   ").hits == []


def test_hits_carry_provenance(index, embedder):
    conn, vid = index
    hit = search_version(conn, vid, embedder, "Who decides appeals?", top_k=1).hits[0]
    assert hit.filename == "penalties.md" and hit.section_path.endswith("Appeals")
    assert hit.to_dict(snippet_chars=40)["text"].endswith("…")


# ---------------------------------------------------------------- versioning


def test_search_uses_only_the_active_version(conn, embedder, settings):
    kb_id = kb.create_kb(conn, "K", "", embedder)
    v1 = kb.target_version(conn, kb_id)
    ingest_document(
        conn,
        v1,
        "old.md",
        b"# Old\n\nThe old rule is about zebras and nothing else here.",
        embedder,
        settings,
    )
    v2 = kb.start_replacement(conn, kb_id, embedder)
    ingest_document(
        conn,
        v2,
        "new.md",
        b"# New\n\nThe new rule is about giraffes and nothing else here.",
        embedder,
        settings,
    )

    # while v2 is still being built, searches see only v1
    assert [
        h.filename for h in search_kb(conn, kb_id, embedder, "zebras", mode="keyword").hits
    ] == ["old.md"]
    assert search_kb(conn, kb_id, embedder, "giraffes", mode="keyword").hits == []

    kb.activate_version(conn, v2)
    assert search_kb(conn, kb_id, embedder, "zebras", mode="keyword").hits == []
    assert [
        h.filename for h in search_kb(conn, kb_id, embedder, "giraffes", mode="keyword").hits
    ] == ["new.md"]


def test_search_kb_refuses_a_different_embedding_model(conn, embedder):
    from rag.embed import FakeEmbedder

    class Other(FakeEmbedder):
        model_id = "other-model"

    kb_id = kb.create_kb(conn, "K", "", embedder)
    with pytest.raises(ConflictError, match="different embedding model"):
        search_kb(conn, kb_id, Other(), "anything")


def test_deleted_documents_are_no_longer_found_by_any_mode(conn, embedder, settings):
    kb_id = kb.create_kb(conn, "K", "", embedder)
    vid = kb.target_version(conn, kb_id)
    r = ingest_document(
        conn,
        vid,
        "x.md",
        b"# X\n\nThe quokka protocol applies to every marsupial.",
        embedder,
        settings,
    )
    assert search_kb(conn, kb_id, embedder, "quokka protocol", mode="keyword").hits
    kb.delete_document(conn, r.document_id)
    for mode in ("keyword", "vector", "hybrid"):
        assert search_kb(conn, kb_id, embedder, "quokka protocol", mode=mode).hits == []
