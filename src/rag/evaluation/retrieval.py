"""Retrieval evaluation: does a correct passage appear in the top-k results?

A retrieved chunk is correct if its text contains any `expected` string of the question
(case-insensitive, whitespace-normalised). Matching on text rather than chunk ids keeps a golden set
valid when chunking changes. Run several modes side by side to get an ablation table.

    uv run python -m rag.evaluation.retrieval \
        --corpus eval/sample_corpus --golden eval/sample_golden.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path

from rag import db, kb
from rag.config import Settings
from rag.embed import Embedder, make_embedder
from rag.glossary import mine_acronyms
from rag.ingest.pipeline import ingest_document
from rag.rerank import Reranker, make_reranker
from rag.retrieve import Mode, search_version

KS = (1, 3, 5)


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    expected: tuple[str, ...]
    type: str = ""


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).casefold()


def load_golden(path: Path) -> list[Question]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(Question(d["id"], d["question"], tuple(d["expected"]), d.get("type", "")))
    return out


def is_correct(chunk_text: str, expected: tuple[str, ...]) -> bool:
    t = _norm(chunk_text)
    return any(_norm(e) in t for e in expected)


def first_correct_rank(hit_texts: list[str], expected: tuple[str, ...]) -> int | None:
    for i, text in enumerate(hit_texts, start=1):
        if is_correct(text, expected):
            return i
    return None


def metrics(ranks: list[int | None], ks: tuple[int, ...] = KS) -> dict[str, float]:
    n = len(ranks) or 1
    out = {f"recall@{k}": sum(r is not None and r <= k for r in ranks) / n for k in ks}
    out["mrr"] = sum(1 / r for r in ranks if r) / n
    return out


@dataclass(frozen=True)
class Variant:
    """One pipeline configuration to measure: which search, and which add-ons are switched on."""

    name: str
    mode: Mode
    expand: bool = False
    rerank: bool = False


ABLATION = (
    Variant("vector only", "vector"),
    Variant("keyword only", "keyword"),
    Variant("hybrid", "hybrid"),
    Variant("hybrid + glossary", "hybrid", expand=True),
    Variant("hybrid + rerank", "hybrid", rerank=True),
    Variant("hybrid + glossary + rerank", "hybrid", expand=True, rerank=True),
)


def index_glossary(conn: sqlite3.Connection, version_id: int) -> dict[str, str]:
    texts = [
        r["text"]
        for r in conn.execute("SELECT text FROM chunks WHERE version_id = ?", (version_id,))
    ]
    return mine_acronyms(texts)


def evaluate(
    conn: sqlite3.Connection,
    version_id: int,
    embedder: Embedder,
    golden: list[Question],
    variants: tuple[Variant, ...] = ABLATION,
    ks: tuple[int, ...] = KS,
    reranker: Reranker | None = None,
    glossary: dict[str, str] | None = None,
) -> dict[str, dict]:
    """Per variant: aggregate metrics, metrics by question type, and each question's first-hit rank.

    A variant that needs a reranker is skipped when none is supplied.
    """
    result: dict[str, dict] = {}
    for v in variants:
        if v.rerank and reranker is None:
            continue
        ranks: dict[str, int | None] = {}
        for q in golden:
            res = search_version(
                conn,
                version_id,
                embedder,
                q.question,
                mode=v.mode,
                top_k=max(ks),
                reranker=reranker if v.rerank else None,
                glossary=glossary if v.expand else None,
            )
            ranks[q.id] = first_correct_rank([h.text for h in res.hits], q.expected)
        by_type: dict[str, dict[str, float]] = {}
        for t in sorted({q.type for q in golden if q.type}):
            by_type[t] = metrics([ranks[q.id] for q in golden if q.type == t], ks)
        result[v.name] = {
            "metrics": metrics(list(ranks.values()), ks),
            "by_type": by_type,
            "ranks": ranks,
        }
    return result


def build_index(
    corpus: Path, embedder: Embedder, settings: Settings
) -> tuple[sqlite3.Connection, int]:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    conn = db.open_db(settings.db_path)
    kb_id = kb.create_kb(conn, "eval", "", embedder)
    version_id = kb.target_version(conn, kb_id)
    for path in sorted(corpus.iterdir()):
        if path.is_file():
            r = ingest_document(conn, version_id, path.name, path.read_bytes(), embedder, settings)
            if r.status != "INDEXED":
                raise SystemExit(f"Could not index {path.name}: {r.status} {r.reason}")
    return conn, version_id


def markdown_table(result: dict[str, dict], ks: tuple[int, ...] = KS) -> str:
    head = "| Variant | " + " | ".join(f"Recall@{k}" for k in ks) + " | MRR |"
    lines = [head, "|---|" + "---:|" * (len(ks) + 1)]
    for mode, r in result.items():
        m = r["metrics"]
        cells = " | ".join(f"{m[f'recall@{k}']:.2f}" for k in ks)
        lines.append(f"| {mode} | {cells} | {m['mrr']:.3f} |")
    return "\n".join(lines)


def markdown_by_type(result: dict[str, dict], k: int = 3) -> str:
    """Recall@k for each variant, split by question type: shows where each technique helps."""
    types = sorted({t for r in result.values() for t in r["by_type"]})
    if not types:
        return ""
    lines = ["| Variant | " + " | ".join(types) + " |", "|---|" + "---:|" * len(types)]
    for name, r in result.items():
        cells = " | ".join(f"{r['by_type'][t][f'recall@{k}']:.2f}" for t in types)
        lines.append(f"| {name} | {cells} |")
    return f"Recall@{k} by question type\n\n" + "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--golden", type=Path, required=True)
    ap.add_argument("--embedder", choices=["fastembed", "fake"], default="fastembed")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--reranker", choices=["fastembed", "fake", "none"], default="fastembed")
    ap.add_argument("--rerank-model", default="Xenova/ms-marco-MiniLM-L-12-v2")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(data_dir=Path(tmp), embedder=args.embedder, _env_file=None)
        embedder = make_embedder(args.embedder, args.model, settings.models_dir)
        conn, version_id = build_index(args.corpus, embedder, settings)
        golden = load_golden(args.golden)
        reranker = make_reranker(args.reranker, args.rerank_model, settings.models_dir)
        glossary = index_glossary(conn, version_id)
        result = evaluate(conn, version_id, embedder, golden, reranker=reranker, glossary=glossary)
        rerank_name = getattr(reranker, "model_id", "none")
        print(
            f"{len(golden)} questions | embedder: {embedder.model_id} | "
            f"reranker: {rerank_name} | glossary entries: {len(glossary)}\n"
        )
        print(markdown_table(result))
        by_type = markdown_by_type(result)
        if by_type:
            print("\n" + by_type)
        for name, r in result.items():
            missed = [qid for qid, rank in r["ranks"].items() if rank is None or rank > 5]
            print(f"\n{name}: not in top 5: {', '.join(missed) if missed else 'none'}")
        conn.close()


if __name__ == "__main__":
    main()
