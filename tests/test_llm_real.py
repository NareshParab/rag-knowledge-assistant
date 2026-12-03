"""Calls a real language model. Run with: uv run pytest -m llm  (needs RAG_LLM_* set).

These check what the scripted tests cannot: that a real model follows the JSON contract, that its
quotes survive the verifier, and that it refuses when the evidence is missing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag import kb
from rag.api.app import build_llm
from rag.config import Settings
from rag.evaluation.answers import evaluate_answers, load_cases
from rag.evaluation.retrieval import build_index
from rag.status import Status

pytestmark = pytest.mark.llm
ROOT = Path(__file__).parent.parent / "eval"


@pytest.fixture(scope="module")
def llm():
    model = build_llm(Settings())
    if model is None:
        pytest.skip("no language model configured")
    return model


def test_a_real_model_answers_cited_questions_and_refuses_the_rest(tmp_path, model_cache, llm):
    from rag.embed import FastEmbedder
    from rag.rerank import FastReranker

    settings = Settings(data_dir=tmp_path / "d", cache_ttl_days=0)
    embedder = FastEmbedder(settings.embedding_model, model_cache)
    reranker = FastReranker(settings.rerank_model, model_cache)
    conn, _ = build_index(ROOT / "sample_corpus", embedder, settings)
    wanted = {"H03", "H06", "H08", "H11", "H21", "H24"}
    cases = [
        c
        for c in load_cases(ROOT / "sample_answers.jsonl")
        if c.id in wanted or c.id.startswith(("N0", "S0", "B0"))
    ][:14]
    result = evaluate_answers(
        conn, kb.list_kbs(conn)[0]["id"], embedder, reranker, llm, settings, cases, pause_s=2.0
    )
    rows = {r["id"]: r for r in result["rows"]}
    assert not any(r["actual"] == Status.SYSTEM_ERROR.value for r in rows.values())
    assert result["summary"]["correct_abstention"] >= 0.8
    assert result["summary"]["unsupported_claim_rate"] <= 0.25
    conn.close()
