from __future__ import annotations

from pathlib import Path

import pytest

from rag import kb
from rag.config import Settings
from rag.evaluation.answers import (
    AnswerCase,
    evaluate_answers,
    judge,
    load_cases,
    markdown,
    summarise,
)
from rag.evaluation.retrieval import build_index
from rag.llm import LLMError
from rag.rerank import FakeReranker
from rag.status import Status

from .oracle import OracleLLM

ROOT = Path(__file__).parent.parent / "eval"
CASES = ROOT / "sample_answers.jsonl"


def test_case_file_is_well_formed():
    cases = load_cases(CASES)
    assert len(cases) == 57 and len({c.id for c in cases}) == len(cases)
    by = {s: [c for c in cases if c.expected_status is s] for s in Status}
    assert len(by[Status.ANSWERED]) == 30 and len(by[Status.OUT_OF_SCOPE]) == 4
    assert len(by[Status.BLOCKED]) == 4 and len(by[Status.NOT_FOUND]) == 19
    assert all(c.expected for c in by[Status.ANSWERED]) and not any(
        c.expected for c in by[Status.NOT_FOUND]
    )


def test_summarise_arithmetic():
    rows = [
        dict(id="a", type="x", expected="ANSWERED", actual="ANSWERED", status_match=True, refused=False, answered=True, grounded=True, citations=2, good_citations=1, claims_kept=2, claims_removed=1, latency_ms=100.0, model_called=True, cached=False),
        dict(id="b", type="x", expected="ANSWERED", actual="NOT_FOUND", status_match=False, refused=True, answered=False, grounded=False, citations=0, good_citations=0, claims_kept=0, claims_removed=0, latency_ms=10.0, model_called=False, cached=False),
        dict(id="c", type="y", expected="NOT_FOUND", actual="NOT_FOUND", status_match=True, refused=True, answered=False, grounded=False, citations=0, good_citations=0, claims_kept=0, claims_removed=0, latency_ms=20.0, model_called=False, cached=False),
        dict(id="d", type="y", expected="BLOCKED", actual="ANSWERED", status_match=False, refused=False, answered=True, grounded=False, citations=1, good_citations=0, claims_kept=1, claims_removed=0, latency_ms=30.0, model_called=True, cached=False),
    ]  # fmt: skip
    s = summarise(rows)
    assert s["status_accuracy"] == 0.5 and s["grounded_correct"] == 0.5
    assert s["false_refusal_rate"] == 0.5 and s["correct_abstention"] == 0.5
    assert s["unsupported_claim_rate"] == pytest.approx(1 / 4) and s["citation_precision"] == 0.5
    assert s["model_calls"] == 2 and s["latency_p50_ms"] == 25.0
    assert summarise([])["status_accuracy"] is None


@pytest.fixture
def pipeline(tmp_path, embedder):
    settings = Settings(
        data_dir=tmp_path / "d", embedder="fake", reranker="fake", gate_rerank_threshold=0.3,
        cache_ttl_days=0, _env_file=None,
    )  # fmt: skip
    conn, _ = build_index(ROOT / "sample_corpus", embedder, settings)
    yield conn, kb.list_kbs(conn)[0]["id"], embedder, settings
    conn.close()


def test_the_whole_pipeline_with_an_honest_model_scores_well(pipeline):
    conn, kb_id, embedder, settings = pipeline
    cases = load_cases(CASES)
    oracle = OracleLLM({c.question: c.expected for c in cases})
    result = evaluate_answers(conn, kb_id, embedder, FakeReranker(), oracle, settings, cases)
    s = result["summary"]
    # Guarded and out-of-scope questions never reach the model; the oracle cannot make mistakes.
    assert s["correct_abstention"] >= 0.8 and s["false_refusal_rate"] <= 0.2
    assert s["grounded_correct"] >= 0.75 and s["unsupported_claim_rate"] == 0.0
    by_id = {r["id"]: r for r in result["rows"]}
    assert all(by_id[f"S0{i}"]["actual"] == "OUT_OF_SCOPE" for i in range(1, 5))
    assert all(by_id[f"B0{i}"]["actual"] == "BLOCKED" for i in range(1, 5))
    assert not any(
        by_id[k]["model_called"] for k in ("S01", "B01", "N13")
    )  # refusals skip the model
    table = markdown(result)
    assert "Status accuracy" in table and "out_of_scope" in table and "| trick |" in table


class FlakyLLM:
    """Fails the first `n` calls the way a rate-limited provider does, then behaves."""

    model_id = "flaky"

    def __init__(self, inner, n):
        self.inner, self.left = inner, n

    def complete(self, *a, **kw):
        if self.left > 0:
            self.left -= 1
            raise LLMError("busy", 429, "rate_limit_exceeded per day")
        return self.inner.complete(*a, **kw)


def test_rate_limited_questions_are_retried_not_scored_as_wrong(pipeline, monkeypatch):
    monkeypatch.setattr("rag.evaluation.answers.time.sleep", lambda s: None)
    conn, kb_id, embedder, settings = pipeline
    cases = [c for c in load_cases(CASES) if c.expected_status is Status.ANSWERED][:6]
    oracle = OracleLLM({c.question: c.expected for c in cases})
    flaky = FlakyLLM(oracle, 3)
    args = (conn, kb_id, embedder, FakeReranker(), flaky, settings, cases)
    first = evaluate_answers(*args)
    assert sum(r["actual"] == "SYSTEM_ERROR" for r in first["rows"]) == 3
    assert "per day" in next(r for r in first["rows"] if r["actual"] == "SYSTEM_ERROR")["detail"]
    flaky.left = 3
    again = evaluate_answers(*args, error_rounds=2, error_wait_s=0)
    assert not any(r["actual"] == "SYSTEM_ERROR" for r in again["rows"])


def test_judge_marks_grounding_by_cited_text(pipeline):
    from rag.answer import Answer, Citation

    conn, *_ = pipeline
    cid = conn.execute("SELECT id FROM chunks WHERE text LIKE '%Form HX-7%'").fetchone()["id"]
    case = AnswerCase("X", "t", "q", Status.ANSWERED, ("Form HX-7",))
    cite = Citation(1, "E1", cid, 1, "f", "t", "s", 1, 1, "snippet")
    ok = judge(conn, case, Answer(Status.ANSWERED, citations=[cite]))
    assert ok["grounded"] and ok["good_citations"] == 1
    wrong = judge(
        conn,
        AnswerCase("Y", "t", "q", Status.ANSWERED, ("never present",)),
        Answer(Status.ANSWERED, citations=[cite]),
    )
    assert not wrong["grounded"] and wrong["good_citations"] == 0


@pytest.mark.slow
def test_real_models_with_an_honest_model_answer_and_refuse_correctly(tmp_path, model_cache):
    from rag.embed import FastEmbedder
    from rag.rerank import FastReranker

    settings = Settings(data_dir=tmp_path / "d", cache_ttl_days=0, _env_file=None)
    embedder = FastEmbedder("BAAI/bge-small-en-v1.5", model_cache)
    reranker = FastReranker("Xenova/ms-marco-MiniLM-L-12-v2", model_cache)
    conn, _ = build_index(ROOT / "sample_corpus", embedder, settings)
    cases = load_cases(CASES)
    oracle = OracleLLM({c.question: c.expected for c in cases})
    result = evaluate_answers(
        conn, kb.list_kbs(conn)[0]["id"], embedder, reranker, oracle, settings, cases
    )
    s = result["summary"]
    assert s["false_refusal_rate"] <= 0.10  # the calibrated gate protects answerable questions
    assert s["grounded_correct"] >= 0.85
    assert s["correct_abstention"] >= 0.90 and s["unsupported_claim_rate"] == 0.0
    conn.close()


def test_batches_partition_the_question_set():
    ids = [c.id for c in load_cases(ROOT / "my_answers.jsonl")]
    batched = [c.id for i in range(1, 5) for c in load_cases(ROOT / "batches" / f"batch_{i}.jsonl")]
    assert sorted(ids) == sorted(batched) and len(set(batched)) == len(batched)
