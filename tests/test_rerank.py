from __future__ import annotations

import pytest

from rag import kb
from rag.evaluation.retrieval import build_index
from rag.ingest.pipeline import ingest_document
from rag.rerank import FakeReranker, make_reranker
from rag.retrieve import search_kb, search_version
from tests.test_retrieve import CORPUS


class Scripted:
    """A reranker whose scores we control, to prove the order really comes from it."""

    model_id = "scripted"

    def __init__(self, prefer: str):
        self.prefer = prefer
        self.seen: list[str] = []

    def score(self, query, texts):
        self.seen = texts
        return [10.0 if self.prefer in t else 0.0 for t in texts]


@pytest.fixture
def index(settings, embedder):
    conn, vid = build_index(CORPUS, embedder, settings)
    yield conn, vid
    conn.close()


def test_fake_reranker_scores_by_overlap():
    r = FakeReranker()
    s = r.score(
        "late penalty euro", ["a penalty of 250 euro for late filing", "nothing relevant here"]
    )
    assert s[0] > s[1] and s[1] == 0.0
    assert r.score("the of", ["x"]) == [0.0]


def test_make_reranker_kinds():
    assert make_reranker("none", "m") is None
    assert make_reranker("fake", "m").model_id == "fake-overlap"


def test_reranker_decides_the_final_order_and_hits_record_both_ranks(index, embedder):
    conn, vid = index
    plain = search_version(conn, vid, embedder, "penalty for late filing", top_k=5)
    target = plain.hits[3]  # something the first stage ranked 4th
    rer = Scripted(prefer=target.text[:40])
    res = search_version(conn, vid, embedder, "penalty for late filing", top_k=5, reranker=rer)
    assert res.hits[0].chunk_id == target.chunk_id
    assert res.hits[0].pre_rerank_rank == 4 and res.hits[0].rerank_score == 10.0
    assert res.hits[0].score == 10.0 and res.hits[0].fused_score is not None
    assert res.trace["reranked"] and res.trace["rerank_model"] == "scripted"
    assert "rerank_ms" in res.trace["timings_ms"]


def test_reranker_sees_heading_context_with_each_passage(index, embedder):
    conn, vid = index
    rer = Scripted(prefer="zzz")
    search_version(conn, vid, embedder, "appeal", top_k=3, reranker=rer)
    assert all(" > " in t.split("\n", 1)[0] for t in rer.seen)  # "title > section" first line
    assert any("Appeals" in t.split("\n", 1)[0] for t in rer.seen)


def test_only_the_top_candidates_are_reranked(index, embedder):
    conn, vid = index
    rer = Scripted(prefer="zzz")
    search_version(conn, vid, embedder, "report", top_k=3, reranker=rer, rerank_depth=5)
    assert len(rer.seen) == 5
    search_version(conn, vid, embedder, "report", top_k=8, reranker=rer, rerank_depth=5)
    assert len(rer.seen) == 8  # never fewer than top_k, or good hits could be cut


def test_no_reranker_means_no_rerank_fields(index, embedder):
    conn, vid = index
    res = search_version(conn, vid, embedder, "penalty", top_k=3)
    assert not res.trace["reranked"]
    assert all(h.rerank_score is None and h.pre_rerank_rank is None for h in res.hits)


def test_ties_keep_the_first_stage_order(index, embedder):
    conn, vid = index

    class Flat:
        model_id = "flat"

        def score(self, q, texts):
            return [1.0] * len(texts)

    base = [h.chunk_id for h in search_version(conn, vid, embedder, "report", top_k=6).hits]
    flat = [
        h.chunk_id
        for h in search_version(conn, vid, embedder, "report", top_k=6, reranker=Flat()).hits
    ]
    assert flat == base


def test_search_kb_applies_the_knowledge_bases_glossary(conn, embedder, settings):
    kb_id = kb.create_kb(conn, "K", "", embedder)
    v = kb.target_version(conn, kb_id)
    doc = (
        b"# Rules\n\n## Scope\n\nThese rules cover every vessel visiting the "
        b"Northern Coast Authority harbours.\n\n"
        b"## Notes\n\nThe Northern Coast Authority (NCA) keeps a public register of operators.\n"
    )
    ingest_document(conn, v, "r.md", doc, embedder, settings)
    kb.refresh_auto_glossary(conn, kb_id)
    on = search_kb(
        conn, kb_id, embedder, "which vessels do NCA rules cover", mode="keyword", top_k=3
    )
    off = search_kb(
        conn,
        kb_id,
        embedder,
        "which vessels do NCA rules cover",
        mode="keyword",
        top_k=3,
        expand=False,
    )
    assert on.trace["expansions"] == [{"matched": "NCA", "added": "Northern Coast Authority"}]
    assert off.trace["expansions"] == []
    assert "visiting" in on.hits[0].text  # found through the expansion, not the literal "NCA"
