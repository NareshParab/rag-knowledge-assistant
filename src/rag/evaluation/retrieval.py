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
from rag.ingest.pipeline import ingest_document
from rag.retrieve import Mode, search_version

KS = (1, 3, 5)


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    expected: tuple[str, ...]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).casefold()


def load_golden(path: Path) -> list[Question]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(Question(d["id"], d["question"], tuple(d["expected"])))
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


def evaluate(
    conn: sqlite3.Connection,
    version_id: int,
    embedder: Embedder,
    golden: list[Question],
    modes: tuple[Mode, ...] = ("vector", "keyword", "hybrid"),
    ks: tuple[int, ...] = KS,
) -> dict[str, dict]:
    """Per mode: aggregate metrics plus the rank of the first correct chunk for each question."""
    result: dict[str, dict] = {}
    for mode in modes:
        ranks: dict[str, int | None] = {}
        for q in golden:
            res = search_version(conn, version_id, embedder, q.question, mode=mode, top_k=max(ks))
            ranks[q.id] = first_correct_rank([h.text for h in res.hits], q.expected)
        result[mode] = {"metrics": metrics(list(ranks.values()), ks), "ranks": ranks}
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
    head = "| Mode | " + " | ".join(f"Recall@{k}" for k in ks) + " | MRR |"
    lines = [head, "|---|" + "---:|" * (len(ks) + 1)]
    for mode, r in result.items():
        m = r["metrics"]
        cells = " | ".join(f"{m[f'recall@{k}']:.2f}" for k in ks)
        lines.append(f"| {mode} | {cells} | {m['mrr']:.3f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--golden", type=Path, required=True)
    ap.add_argument("--embedder", choices=["fastembed", "fake"], default="fastembed")
    ap.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(data_dir=Path(tmp), embedder=args.embedder, _env_file=None)
        embedder = make_embedder(args.embedder, args.model, settings.models_dir)
        conn, version_id = build_index(args.corpus, embedder, settings)
        golden = load_golden(args.golden)
        result = evaluate(conn, version_id, embedder, golden)
        print(f"{len(golden)} questions, embedder: {embedder.model_id}\n")
        print(markdown_table(result))
        for mode, r in result.items():
            missed = [qid for qid, rank in r["ranks"].items() if rank is None or rank > 5]
            print(f"\n{mode}: not in top 5: {', '.join(missed) if missed else 'none'}")
        conn.close()


if __name__ == "__main__":
    main()
