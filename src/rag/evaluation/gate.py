"""Calibrate the evidence gate from data.

For answerable questions the best retrieved passage should score high; for questions the documents
cannot answer it should score low. This sweeps the threshold and reports how many answerable
questions would still reach the model and how many unanswerable ones would be stopped, then
recommends the cut that does best on both.

"Near miss" questions (on topic but not actually answered) are reported, not used for the choice:
retrieval cannot tell them apart from real questions, so the verifier and the model must.

    uv run python -m rag.evaluation.gate --corpus eval/sample_corpus \\
        --answerable eval/sample_golden_hard.jsonl --unanswerable eval/sample_golden_abstain.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import statistics
import tempfile
from dataclasses import dataclass
from pathlib import Path

from rag.config import Settings
from rag.embed import Embedder, make_embedder
from rag.evaluation.retrieval import Question, build_index, index_glossary, load_golden
from rag.gate import gate_value
from rag.rerank import Reranker, make_reranker
from rag.retrieve import search_version

BLOCKABLE = ("not_in_docs", "unrelated")


@dataclass
class Signal:
    id: str
    type: str
    rerank: float | None
    vector: float | None


def collect_signals(
    conn,
    version_id: int,
    embedder: Embedder,
    reranker: Reranker | None,
    glossary: dict[str, str],
    questions: list[Question],
    top_k: int = 8,
) -> list[Signal]:
    """The same retrieval the answer pipeline runs, recording the best score it would gate on."""
    out = []
    for q in questions:
        res = search_version(
            conn, version_id, embedder, q.question, mode="hybrid", top_k=top_k,
            reranker=reranker, glossary=glossary,
        )  # fmt: skip
        out.append(
            Signal(q.id, q.type, gate_value(res.hits, "rerank"), gate_value(res.hits, "vector"))
        )
    return out


def sweep(
    answerable: list[float], unanswerable: list[float]
) -> tuple[float, list[tuple[float, float, float, float]]]:
    """Return (recommended threshold, rows of (cut, answerable pass, unanswerable block, balance)).

    Candidates are midpoints between consecutive observed scores. The recommendation maximises
    balanced accuracy; among equally good cuts it takes the middle of the widest plateau.
    """
    values = sorted(set(answerable) | set(unanswerable))
    if not values:
        raise ValueError("no scores to sweep")
    cuts = [values[0] - 1e-6] + [(a + b) / 2 for a, b in itertools.pairwise(values)]
    cuts.append(values[-1] + 1e-6)
    rows = []
    for t in cuts:
        keep = sum(v >= t for v in answerable) / len(answerable) if answerable else 0.0
        block = sum(v < t for v in unanswerable) / len(unanswerable) if unanswerable else 0.0
        rows.append((t, keep, block, (keep + block) / 2))
    best = max(r[3] for r in rows)
    plateau = [r[0] for r in rows if r[3] >= best - 1e-12]
    # middle of the longest run of consecutive best cuts
    runs, run = [], [plateau[0]]
    for a, b in itertools.pairwise(plateau):
        if cuts.index(b) == cuts.index(a) + 1:
            run.append(b)
        else:
            runs.append(run)
            run = [b]
    runs.append(run)
    longest = max(runs, key=len)
    return (longest[0] + longest[-1]) / 2, rows


def recommend_single(
    answerable: list[float], blockable: list[float], min_keep: float = 0.95
) -> tuple[float, float, float]:
    """Highest threshold that still lets `min_keep` of answerable questions through.

    Returns (threshold, share of answerable kept, share of unanswerable blocked). Protecting
    answerable questions comes first: a wrong "not found" is worse than letting a weak question
    reach the model, which still has the verifier behind it.
    """
    ranked = sorted(answerable, reverse=True)
    need = max(1, -(-len(ranked) * min_keep // 1)) if ranked else 0  # ceil
    need = min(int(need), len(ranked))
    t = ranked[need - 1] - 1e-6 if ranked else 0.0
    keep = sum(v >= t for v in answerable) / len(answerable) if answerable else 0.0
    block = sum(v < t for v in blockable) / len(blockable) if blockable else 0.0
    return t, keep, block


def _describe(values: list[float]) -> str:
    if not values:
        return "n/a"
    return f"min {min(values):.2f} | median {statistics.median(values):.2f} | max {max(values):.2f}"


def report(signals_a: list[Signal], signals_u: list[Signal], signal: str) -> str:
    get = (lambda s: s.rerank) if signal == "rerank" else (lambda s: s.vector)
    a = [get(s) for s in signals_a if get(s) is not None]
    blockable = [get(s) for s in signals_u if s.type in BLOCKABLE and get(s) is not None]
    near = [get(s) for s in signals_u if s.type == "near_miss" and get(s) is not None]
    t, _ = sweep(a, blockable)  # type: ignore[arg-type]
    keep = sum(v >= t for v in a) / len(a)  # type: ignore[operator]
    block = sum(v < t for v in blockable) / len(blockable)  # type: ignore[operator]
    near_pass = sum(v >= t for v in near) / len(near) if near else 0.0  # type: ignore[operator]
    t95, keep95, block95 = recommend_single(a, blockable)  # type: ignore[arg-type]
    lines = [
        f"## Signal: {signal}",
        f"answerable ({len(a)}):     {_describe(a)}",  # type: ignore[arg-type]
        f"should refuse ({len(blockable)}): {_describe(blockable)}",  # type: ignore[arg-type]
        f"near misses ({len(near)}):   {_describe(near)}",  # type: ignore[arg-type]
        "",
        f"Recommended threshold: {t:.3f}",
        f"  answerable questions that still reach the model: {keep:.0%}",
        f"  off-topic / absent questions stopped by the gate:  {block:.0%}",
        f"  near misses still reaching the model (the verifier must catch these): {near_pass:.0%}",
        "",
        f"Protecting answerable questions first (keep at least 95%): threshold {t95:.3f}",
        f"  answerable kept: {keep95:.0%} | off-topic / absent stopped: {block95:.0%}",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--answerable", type=Path, required=True)
    ap.add_argument("--unanswerable", type=Path, required=True)
    ap.add_argument("--embedder", choices=["fastembed", "fake"], default="fastembed")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--reranker", choices=["fastembed", "fake", "none"], default="fastembed")
    ap.add_argument("--rerank-model", default="Xenova/ms-marco-MiniLM-L-12-v2")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(data_dir=Path(tmp), embedder=args.embedder, _env_file=None)
        embedder = make_embedder(args.embedder, args.model, settings.models_dir)
        reranker = make_reranker(args.reranker, args.rerank_model, settings.models_dir)
        conn, version_id = build_index(args.corpus, embedder, settings)
        glossary = index_glossary(conn, version_id)
        sa = collect_signals(
            conn, version_id, embedder, reranker, glossary, load_golden(args.answerable)
        )
        su = collect_signals(
            conn, version_id, embedder, reranker, glossary, load_golden(args.unanswerable)
        )
        if reranker is not None:
            print(report(sa, su, "rerank") + "\n")
        print(report(sa, su, "vector"))
        conn.close()


if __name__ == "__main__":
    main()
