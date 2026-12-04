"""Hybrid retrieval: keyword search (BM25) + vector search, merged with Reciprocal Rank Fusion.

Keyword search catches exact terms (numbers, form codes, acronyms); vector search catches meaning
and paraphrase. RRF merges the two ranked lists by position, so neither score scale dominates.
Every stage's rank and score is kept on the hit, which is what the pipeline inspector will show.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from typing import Literal

import sqlite_vec

from rag import db, kb
from rag.embed import Embedder
from rag.errors import ConflictError
from rag.glossary import expand_query
from rag.rerank import Reranker
from rag.retrieve_text import STOPWORDS, fts_query  # noqa: F401

Mode = Literal["hybrid", "keyword", "vector"]


def keyword_search(
    conn: sqlite3.Connection, version_id: int, query: str, limit: int
) -> list[tuple[int, float]]:
    """(chunk_id, bm25) best first. BM25 scores are negative in SQLite: lower is better."""
    q = fts_query(query)
    if q is None:
        return []
    rows = conn.execute(
        "SELECT rowid, bm25(chunks_fts, 1.0, 1.5, 0.0) AS score FROM chunks_fts "
        "WHERE chunks_fts MATCH ? AND version_id = ? ORDER BY score LIMIT ?",
        (q, version_id, limit),
    ).fetchall()
    return [(int(r["rowid"]), float(r["score"])) for r in rows]


def vector_search(
    conn: sqlite3.Connection, version_id: int, embedder: Embedder, query: str, limit: int
) -> list[tuple[int, float]]:
    """(chunk_id, cosine similarity) best first."""
    if not query.strip():
        return []
    qv = sqlite_vec.serialize_float32(embedder.embed_query(query))
    rows = conn.execute(
        f"SELECT rowid, distance FROM {db.vec_table(version_id)} "  # noqa: S608
        "WHERE embedding MATCH ? AND k = ? ORDER BY distance",
        (qv, limit),
    ).fetchall()
    return [(int(r["rowid"]), 1.0 - float(r["distance"])) for r in rows]


def rrf(
    rankings: list[list[int]], k: int = 60, weights: list[float] | None = None
) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of weight / (k + rank)."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    for ranking, w in zip(rankings, weights, strict=True):
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
    return scores


@dataclass
class Hit:
    chunk_id: int
    document_id: int
    filename: str
    title: str
    section_path: str
    page_start: int | None
    page_end: int | None
    text: str
    score: float  # final ranking score (the reranker's if used, else the fused/stage score)
    keyword_rank: int | None = None
    keyword_score: float | None = None
    vector_rank: int | None = None
    vector_similarity: float | None = None
    fused_score: float | None = None
    pre_rerank_rank: int | None = None
    rerank_score: float | None = None

    def to_dict(self, snippet_chars: int | None = 400) -> dict:
        d = dict(self.__dict__)
        if snippet_chars is not None and len(self.text) > snippet_chars:
            d["text"] = self.text[: snippet_chars - 1].rstrip() + "\u2026"
        return d


@dataclass
class SearchResult:
    hits: list[Hit]
    trace: dict = field(default_factory=dict)


def _load_hits(conn: sqlite3.Connection, ids: list[int]) -> dict[int, sqlite3.Row]:
    if not ids:
        return {}
    marks = ",".join("?" * len(ids))
    rows = conn.execute(
        "SELECT c.id, c.document_id, c.text, c.section_path, c.page_start, c.page_end, "  # noqa: S608
        "d.filename, d.title FROM chunks c JOIN documents d ON d.id = c.document_id "
        f"WHERE c.id IN ({marks})",
        ids,
    ).fetchall()
    return {int(r["id"]): r for r in rows}


def passage_for_reranking(row: sqlite3.Row) -> str:
    """Passage text plus its heading context, so "Article 3: Penalties" counts as evidence."""
    head = " > ".join(p for p in (row["title"], row["section_path"]) if p)
    return f"{head}\n{row['text']}" if head else row["text"]


def search_version(
    conn: sqlite3.Connection,
    version_id: int,
    embedder: Embedder,
    query: str,
    *,
    mode: Mode = "hybrid",
    top_k: int = 8,
    candidates: int = 30,
    rrf_k: int = 60,
    reranker: Reranker | None = None,
    rerank_depth: int = 20,
    glossary: dict[str, str] | None = None,
) -> SearchResult:
    t0 = time.perf_counter()
    timings: dict[str, float] = {}

    search_text, expansions = (query, [])
    if glossary:
        search_text, expansions = expand_query(query, glossary)

    kw: list[tuple[int, float]] = []
    vec: list[tuple[int, float]] = []
    if mode in ("hybrid", "keyword"):
        t = time.perf_counter()
        kw = keyword_search(conn, version_id, search_text, candidates)
        timings["keyword_ms"] = round((time.perf_counter() - t) * 1000, 2)
    if mode in ("hybrid", "vector"):
        t = time.perf_counter()
        vec = vector_search(conn, version_id, embedder, search_text, candidates)
        timings["vector_ms"] = round((time.perf_counter() - t) * 1000, 2)

    kw_rank = {cid: i for i, (cid, _) in enumerate(kw, start=1)}
    kw_score = dict(kw)
    vec_rank = {cid: i for i, (cid, _) in enumerate(vec, start=1)}
    vec_sim = dict(vec)

    if mode == "hybrid":
        fused = rrf([[c for c, _ in kw], [c for c, _ in vec]], k=rrf_k)
    elif mode == "keyword":
        fused = {c: -s for c, s in kw}  # higher is better
    else:
        fused = dict(vec)
    fused_order = sorted(fused, key=lambda c: (-fused[c], c))
    pre_rank = {c: i for i, c in enumerate(fused_order, start=1)}

    rerank_scores: dict[int, float] = {}
    if reranker is not None and fused_order:
        t = time.perf_counter()
        pool = fused_order[: max(rerank_depth, top_k)]
        pool_rows = _load_hits(conn, pool)
        pool = [c for c in pool if c in pool_rows]
        scores = reranker.score(search_text, [passage_for_reranking(pool_rows[c]) for c in pool])
        rerank_scores = dict(zip(pool, scores, strict=True))
        order = sorted(pool, key=lambda c: (-rerank_scores[c], pre_rank[c]))[:top_k]
        rows = pool_rows
        timings["rerank_ms"] = round((time.perf_counter() - t) * 1000, 2)
    else:
        order = fused_order[:top_k]
        rows = _load_hits(conn, order)

    hits = [
        Hit(
            chunk_id=c,
            document_id=rows[c]["document_id"],
            filename=rows[c]["filename"],
            title=rows[c]["title"],
            section_path=rows[c]["section_path"],
            page_start=rows[c]["page_start"],
            page_end=rows[c]["page_end"],
            text=rows[c]["text"],
            score=rerank_scores[c] if c in rerank_scores else fused[c],
            keyword_rank=kw_rank.get(c),
            keyword_score=kw_score.get(c),
            vector_rank=vec_rank.get(c),
            vector_similarity=vec_sim.get(c),
            fused_score=fused.get(c),
            pre_rerank_rank=pre_rank.get(c) if rerank_scores else None,
            rerank_score=rerank_scores.get(c),
        )
        for c in order
        if c in rows
    ]
    timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    trace = {
        "mode": mode,
        "version_id": version_id,
        "query": query,
        "search_text": search_text,
        "expansions": expansions,
        "fts_query": fts_query(search_text) if mode != "vector" else None,
        "keyword_candidates": len(kw),
        "vector_candidates": len(vec),
        "best_vector_similarity": max(vec_sim.values()) if vec_sim else None,
        "reranked": bool(rerank_scores),
        "rerank_model": reranker.model_id if rerank_scores and reranker else None,
        "rerank_depth": rerank_depth if rerank_scores else None,
        "timings_ms": timings,
    }
    return SearchResult(hits, trace)


def search_kb(
    conn: sqlite3.Connection,
    kb_id: int,
    embedder: Embedder,
    query: str,
    *,
    expand: bool = True,
    **kwargs: object,
) -> SearchResult:
    """Search the ACTIVE version of a knowledge base (never one still being built)."""
    version = kb.active_version(conn, kb_id)
    if version["embedding_model"] != embedder.model_id:
        raise ConflictError("This knowledge base was indexed with a different embedding model.")
    glossary = kb.get_glossary(conn, kb_id) if expand else None
    return search_version(
        conn,
        int(version["id"]),
        embedder,
        query,
        glossary=glossary,
        **kwargs,  # type: ignore[arg-type]
    )
