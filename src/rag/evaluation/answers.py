"""End-to-end answer evaluation: the metrics the project is judged on.

For each question it runs the whole pipeline (guard, search, gate, model, verifier) and compares
the outcome with what a correct system should do. Run with a real model to get real numbers;
with a scripted model it checks the pipeline itself.

    RAG_LLM_BASE_URL=... RAG_LLM_API_KEY=... RAG_LLM_MODEL=... \\
        uv run python -m rag.evaluation.answers --corpus eval/sample_corpus \\
        --cases eval/sample_answers.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from rag import kb
from rag.answer import Answer, answer_question
from rag.config import Settings
from rag.embed import Embedder, make_embedder
from rag.evaluation.retrieval import build_index, is_correct
from rag.llm import ChatLLM
from rag.rerank import Reranker, make_reranker
from rag.status import Status

REFUSALS = {Status.NOT_FOUND, Status.OUT_OF_SCOPE, Status.BLOCKED}


@dataclass(frozen=True)
class AnswerCase:
    id: str
    type: str
    question: str
    expected_status: Status
    expected: tuple[str, ...] = ()
    # What kind of reasoning the question needs: "single" (one passage), "multi" (the answer is
    # spread over several passages) or "trap" (the right answer is a "no" or a qualification, so
    # a claim that flips the meaning of a real quote would be wrong).
    kind: str = "single"
    must_include_any: tuple[str, ...] = ()  # answer text must contain at least one (any case)
    must_not_include: tuple[str, ...] = ()  # answer text must contain none of these


def load_cases(path: Path) -> list[AnswerCase]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(
                AnswerCase(
                    d["id"],
                    d.get("type", ""),
                    d["question"],
                    Status(d["expected_status"]),
                    tuple(d.get("expected", [])),
                    d.get("kind", "single"),
                    tuple(d.get("must_include_any", [])),
                    tuple(d.get("must_not_include", [])),
                )
            )
    return out


def _chunk_text(conn: sqlite3.Connection, chunk_id: int) -> str:
    row = conn.execute("SELECT text FROM chunks WHERE id = ?", (chunk_id,)).fetchone()
    return row["text"] if row else ""


def _detail(ans: Answer) -> str:
    """Why an answer ended as it did (error, gate, verifier). Never contains claim text."""
    t = ans.trace
    gen = t.get("generation") or {}
    parts = []
    if gen.get("error") or gen.get("error_status"):
        code = gen.get("error") or gen.get("error_status")
        parts.append(f"model error {code} {gen.get('error_reason', '')}".strip())
    if gen.get("attempts", 1) and gen.get("attempts", 1) > 1:
        parts.append(f"{gen['attempts']} attempts")
    if (t.get("gate") or {}).get("passed") is False:
        parts.append("stopped by the evidence gate")
    removed = (t.get("verification") or {}).get("removed") or []
    if removed:
        parts.append(f"verifier removed {len(removed)}: {'; '.join(map(str, removed))[:200]}")
    for reason, claim, quote in (t.get("verification") or {}).get("debug") or []:
        parts.append(f"[{reason}] claim: {claim[:160]!r} quote: {quote[:120]!r}")
    for c in (t.get("entailment") or {}).get("claims") or []:
        if c.get("verdict") not in (None, "ok"):
            parts.append(
                f"[{c['verdict']} contra={c['contradiction']} entail={c['entailment']}"
                f" second={c['second_entailment']}] claim: {str(c.get('claim', ''))[:160]!r}"
                f" premise: {str(c.get('premise', ''))[:260]!r}"
            )
    if ans.missing:
        parts.append("model said the evidence was missing")
    return " | ".join(parts)


def judge(conn: sqlite3.Connection, case: AnswerCase, ans: Answer) -> dict:
    """Score one answer. Refusals and grounding are judged by text match, not by a model."""
    refused = ans.status in REFUSALS
    answered = ans.status in (Status.ANSWERED, Status.PARTIALLY_SUPPORTED)
    cited = [_chunk_text(conn, c.chunk_id) for c in ans.citations]
    grounded = any(is_correct(t, case.expected) for t in cited) if case.expected else False
    good_citations = sum(is_correct(t, case.expected) for t in cited) if case.expected else 0
    # multi-passage: every expected evidence sentence must be present in some cited passage
    covered = bool(case.expected) and all(is_correct(" ".join(cited), (e,)) for e in case.expected)
    joined = " ".join(cited)
    missed = [e[:140] for e in case.expected if not is_correct(joined, (e,))] if answered else []
    low = ans.text.casefold()
    text_ok = None
    if case.must_include_any or case.must_not_include:
        text_ok = answered and (
            not case.must_include_any or any(w.casefold() in low for w in case.must_include_any)
        ) and not any(w.casefold() in low for w in case.must_not_include)  # fmt: skip
    removed = (ans.trace.get("verification") or {}).get("removed") or []
    return {
        "id": case.id,
        "type": case.type,
        "kind": case.kind,
        "expected": case.expected_status.value,
        "actual": ans.status.value,
        "status_match": ans.status is case.expected_status,
        "refused": refused,
        "answered": answered,
        "grounded": grounded,
        "covered": covered,
        "missed_evidence": missed,
        "text_ok": text_ok,
        "entailment_removed": sum(r in ("contradicted", "not_entailed") for r in removed),
        "citations": len(cited),
        "good_citations": good_citations,
        "claims_kept": len(ans.claims),
        "claims_removed": ans.removed_claims,
        "latency_ms": ans.trace.get("total_ms"),
        "model_called": "generation" in ans.trace,
        "cached": ans.cached,
        "detail": _detail(ans),
    }


def summarise(rows: list[dict]) -> dict:
    ans_rows = [r for r in rows if r["expected"] == "ANSWERED"]
    ref_rows = [r for r in rows if r["expected"] in {s.value for s in REFUSALS}]
    kept = sum(r["claims_kept"] for r in rows)
    removed = sum(r["claims_removed"] for r in rows)
    cites = sum(r["citations"] for r in ans_rows)
    lat = sorted(r["latency_ms"] for r in rows if r["latency_ms"] is not None)

    def share(num: int, den: int) -> float | None:
        return num / den if den else None

    return {
        "questions": len(rows),
        "status_accuracy": share(sum(r["status_match"] for r in rows), len(rows)),
        "grounded_correct": share(
            sum(r["answered"] and r["grounded"] for r in ans_rows), len(ans_rows)
        ),
        "false_refusal_rate": share(sum(r["refused"] for r in ans_rows), len(ans_rows)),
        "correct_abstention": share(sum(r["refused"] for r in ref_rows), len(ref_rows)),
        "unsupported_claim_rate": share(removed, kept + removed),
        "citation_precision": share(sum(r["good_citations"] for r in ans_rows), cites),
        "model_calls": sum(r["model_called"] for r in rows),
        "latency_p50_ms": statistics.median(lat) if lat else None,
        "latency_p95_ms": lat[int(0.95 * (len(lat) - 1))] if lat else None,
        "all_evidence_covered": share(
            sum(r["answered"] and r.get("covered", False) for r in ans_rows), len(ans_rows)
        ),
        "answer_text_correct": share(
            sum(bool(r.get("text_ok")) for r in ans_rows if r.get("text_ok") is not None),
            sum(r.get("text_ok") is not None for r in ans_rows),
        ),
        "claims_removed_by_entailment": sum(r.get("entailment_removed", 0) for r in rows),
    }


def evaluate_answers(
    conn: sqlite3.Connection,
    kb_id: int,
    embedder: Embedder,
    reranker: Reranker | None,
    llm: ChatLLM | None,
    settings: Settings,
    cases: list[AnswerCase],
    pause_s: float = 0.0,
    error_rounds: int = 0,
    error_wait_s: float = 60.0,
) -> dict:
    """Run every case. Cases that fail on the provider's rate limit are retried in later rounds.

    A failed call says nothing about answer quality, so it is retried after a wait rather than
    scored. A case still failing after the last round is reported as a system error.
    """
    results: dict[str, dict] = {}
    streak = 0
    todo = list(cases)
    for rnd in range(error_rounds + 1):
        if rnd:
            print(f"retry round {rnd}: {len(todo)} questions after a {error_wait_s:.0f} s wait")
            time.sleep(error_wait_s)
        failed = []
        for case in todo:
            ans = answer_question(conn, kb_id, embedder, reranker, llm, case.question, settings)
            row = judge(conn, case, ans)
            results[case.id] = row
            print(
                f"[{len(results)}/{len(cases)}] {case.id} {row['actual']}"
                f"{' ' + row['detail'] if row['detail'] else ''}",
                flush=True,
            )
            if ans.status is Status.SYSTEM_ERROR:
                failed.append(case)
                streak += 1
                if streak >= 6 and "per day" in row["detail"]:
                    print(
                        "Daily quota is used up: stopping; run again after it resets.", flush=True
                    )
                    for c in cases:
                        results.setdefault(c.id, _skipped(c))
                    return _result(cases, results)
            else:
                streak = 0
            if pause_s and row["model_called"]:
                time.sleep(pause_s)  # stay under a free tier's per-minute limits
        todo = failed
        if not todo:
            break
    return _result(cases, results)


def _skipped(case: AnswerCase) -> dict:
    return {
        "id": case.id, "type": case.type, "kind": case.kind,
        "expected": case.expected_status.value,
        "actual": "SYSTEM_ERROR", "status_match": False, "refused": False, "answered": False,
        "grounded": False, "covered": False, "text_ok": None, "entailment_removed": 0,
        "citations": 0, "good_citations": 0, "claims_kept": 0,
        "claims_removed": 0, "latency_ms": None, "model_called": False, "cached": False,
        "detail": "not run",
    }  # fmt: skip


def _result(cases: list[AnswerCase], results: dict[str, dict]) -> dict:
    rows = [results[c.id] for c in cases if c.id in results]
    by_type = {}
    for t in sorted({c.type for c in cases if c.type}):
        by_type[t] = summarise([r for r in rows if r["type"] == t])
    by_kind = {}
    for k in sorted({c.kind for c in cases}):
        by_kind[k] = summarise([r for r in rows if r.get("kind") == k])
    return {"summary": summarise(rows), "by_type": by_type, "by_kind": by_kind, "rows": rows}


def saved_result(result: dict, meta: dict) -> dict:
    """The compact form kept on disk and shown by the dashboard: numbers and failures, no text."""
    wrong = [
        {
            "id": r["id"], "type": r["type"], "expected": r["expected"], "actual": r["actual"],
            "reason": re.split(r" \| \[", r["detail"])[0][:300],
        }
        for r in result["rows"]
        if not r["status_match"]
    ]  # fmt: skip
    return {
        "meta": meta,
        "summary": result["summary"],
        "by_type": result["by_type"],
        "by_kind": result.get("by_kind", {}),
        "wrong": wrong,
    }


def _pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def markdown(result: dict) -> str:
    s = result["summary"]
    lines = [
        f"{s['questions']} questions, {s['model_calls']} model calls\n",
        "| Metric | Result |",
        "|---|---:|",
        f"| Status accuracy | {_pct(s['status_accuracy'])} |",
        f"| Answerable, answered with a correct cited passage | {_pct(s['grounded_correct'])} |",
        f"| Answerable, wrongly refused | {_pct(s['false_refusal_rate'])} |",
        f"| Unanswerable or off-limits, correctly refused | {_pct(s['correct_abstention'])} |",
        f"| Claims removed by the verifier | {_pct(s['unsupported_claim_rate'])} |",
        f"| Citation precision | {_pct(s['citation_precision'])} |",
    ]
    if s["latency_p50_ms"] is not None:
        p50, p95 = s["latency_p50_ms"] / 1000, s["latency_p95_ms"] / 1000
        lines.append(f"| Latency p50 / p95 | {p50:.1f} s / {p95:.1f} s |")
    lines += ["", "| Question type | Questions | Status accuracy |", "|---|---:|---:|"]
    for t, m in result["by_type"].items():
        lines.append(f"| {t} | {m['questions']} | {_pct(m['status_accuracy'])} |")
    if len(result.get("by_kind", {})) > 1 or "multi" in result.get("by_kind", {}):
        lines += [
            "",
            "| Reasoning type | Questions | Status | All evidence cited | Answer text right |",
            "|---|---:|---:|---:|---:|",
        ]  # fmt: skip
        for k, m in result["by_kind"].items():
            lines.append(
                f"| {k} | {m['questions']} | {_pct(m['status_accuracy'])} "
                f"| {_pct(m['all_evidence_covered'])} | {_pct(m['answer_text_correct'])} |"
            )
    return "\n".join(lines)


def main() -> None:
    from rag.api.app import build_llm

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--cases", type=Path, required=True)
    ap.add_argument(
        "--pause", type=float, default=0.0, help="seconds to wait after each model call"
    )
    ap.add_argument("--retry-rounds", type=int, default=0, help="rounds that retry failed calls")
    ap.add_argument("--retry-wait", type=float, default=60.0, help="seconds before each round")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions")
    ap.add_argument("--save", help="save the numbers under this name in the results folder")
    ap.add_argument("--note", default="", help="a short note stored with the saved result")
    ap.add_argument("--json", type=Path, help="also write the full result here")
    args = ap.parse_args()

    base = Settings()  # reads RAG_* from the environment / .env
    llm = build_llm(base)
    if llm is None:
        raise SystemExit("No language model configured: set RAG_LLM_BASE_URL and RAG_LLM_MODEL.")
    with tempfile.TemporaryDirectory() as tmp:
        settings = base.model_copy(update={"data_dir": Path(tmp), "cache_ttl_days": 0})
        embedder = make_embedder(settings.embedder, settings.embedding_model, settings.models_dir)
        reranker = make_reranker(settings.reranker, settings.rerank_model, settings.models_dir)
        conn, _ = build_index(args.corpus, embedder, settings)
        kb_id = kb.list_kbs(conn)[0]["id"]
        cases = load_cases(args.cases)
        if args.limit:
            cases = cases[: args.limit]
        result = evaluate_answers(
            conn, kb_id, embedder, reranker, llm, settings, cases, args.pause,
            args.retry_rounds, args.retry_wait,
        )  # fmt: skip
        print(markdown(result))
        bad = [r for r in result["rows"] if not r["status_match"]]
        gaps = [r for r in result["rows"] if r.get("answered") and r.get("missed_evidence")]
        if gaps:
            print(f"\n## Answers that left out expected evidence ({len(gaps)})\n")
            for r in gaps:
                print(
                    f"- {r['id']} ({r['kind']}) cited {r['citations']} chunk(s), "
                    f"missed {len(r['missed_evidence'])}: {r['missed_evidence']}"
                )
        print(f"\n## Wrong status ({len(bad)})\n")
        for r in bad:
            print(f"- {r['id']} expected {r['expected']}, got {r['actual']}: {r['detail']}")
        if args.save:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", args.save):
                raise SystemExit(
                    "--save takes a plain name: letters, digits, dot, dash, underscore."
                )
            meta = {
                "created": datetime.now(UTC).isoformat(timespec="seconds"),
                "model": llm.model_id, "corpus": str(args.corpus), "cases": str(args.cases),
                "questions": len(cases), "note": args.note,
            }  # fmt: skip
            out = base.results_dir / f"{args.save}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(saved_result(result, meta), indent=2), encoding="utf-8")
            print(f"\nSaved to {out}")
        if args.json:
            args.json.write_text(json.dumps(result, indent=2))
        conn.close()


if __name__ == "__main__":
    main()
