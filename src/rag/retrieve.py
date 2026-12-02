"""Hybrid retrieval: keyword search (BM25) + vector search, merged with Reciprocal Rank Fusion.

Keyword search catches exact terms (numbers, form codes, acronyms); vector search catches meaning
and paraphrase. RRF merges the two ranked lists by position, so neither score scale dominates.
Every stage's rank and score is kept on the hit, which is what the pipeline inspector will show.
"""

from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Literal

import sqlite_vec

from rag import db, kb
from rag.embed import Embedder
from rag.errors import ConflictError

Mode = Literal["hybrid", "keyword", "vector"]

_WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "can",
        "could",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "of",
        "on",
        "or",
        "shall",
        "should",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "those",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)


def fts_query(text: str) -> str | None:
    """Turn free text into a safe FTS5 query: quoted terms joined by OR.

    Only letters and digits survive, so user input can never inject FTS operators
    (AND, NEAR, quotes, parentheses, column filters). Stop words are dropped.
    """
    seen: dict[str, None] = {}
    for t in _WORD.findall(text.lower()):
        if t in STOPWORDS or (len(t) < 2 and not t.isdigit()):
            continue
        seen.setdefault(t)
    if not seen:
        return None
    return " OR ".join(f'"{t}"' for t in seen)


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
    score: float  # final ranking score (RRF for hybrid; the stage's own score otherwise)
    keyword_rank: int | None = None
    keyword_score: float | None = None
    vector_rank: int | None = None
    vector_similarity: float | None = None

    def to_dict(self, snippet_chars: int | None = 400) -> dict:
        d = dict(self.__dict__)
        if snippet_chars is not None and len(self.text) > snippet_chars:
            d["text"] = self.text[: snippet_chars - 1].rstrip() + "…"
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
) -> SearchResult:
    t0 = time.perf_counter()
    kw: list[tuple[int, float]] = []
    vec: list[tuple[int, float]] = []
    timings: dict[str, float] = {}

    if mode in ("hybrid", "keyword"):
        t = time.perf_counter()
        kw = keyword_search(conn, version_id, query, candidates)
        timings["keyword_ms"] = round((time.perf_counter() - t) * 1000, 2)
    if mode in ("hybrid", "vector"):
        t = time.perf_counter()
        vec = vector_search(conn, version_id, embedder, query, candidates)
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
    order = sorted(fused, key=lambda c: (-fused[c], c))[:top_k]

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
            score=fused[c],
            keyword_rank=kw_rank.get(c),
            keyword_score=kw_score.get(c),
            vector_rank=vec_rank.get(c),
            vector_similarity=vec_sim.get(c),
        )
        for c in order
        if c in rows
    ]
    timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    trace = {
        "mode": mode,
        "version_id": version_id,
        "fts_query": fts_query(query) if mode != "vector" else None,
        "keyword_candidates": len(kw),
        "vector_candidates": len(vec),
        "best_vector_similarity": max(vec_sim.values()) if vec_sim else None,
        "timings_ms": timings,
    }
    return SearchResult(hits, trace)


def search_kb(
    conn: sqlite3.Connection, kb_id: int, embedder: Embedder, query: str, **kwargs: object
) -> SearchResult:
    """Search the ACTIVE version of a knowledge base (never one still being built)."""
    version = kb.active_version(conn, kb_id)
    if version["embedding_model"] != embedder.model_id:
        raise ConflictError("This knowledge base was indexed with a different embedding model.")
    return search_version(conn, int(version["id"]), embedder, query, **kwargs)  # type: ignore[arg-type]
