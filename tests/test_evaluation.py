from __future__ import annotations

from pathlib import Path

import pytest

from rag.evaluation.retrieval import (
    ABLATION,
    build_index,
    evaluate,
    first_correct_rank,
    index_glossary,
    is_correct,
    load_golden,
    markdown_table,
    metrics,
)

ROOT = Path(__file__).parent.parent / "eval"
CORPUS = ROOT / "sample_corpus"
GOLDEN = ROOT / "sample_golden.jsonl"


def test_metrics():
    m = metrics([1, 3, None, 6])
    assert m["recall@1"] == 0.25 and m["recall@3"] == 0.5 and m["recall@5"] == 0.5
    assert m["mrr"] == pytest.approx((1 + 1 / 3 + 0 + 1 / 6) / 4)
    assert metrics([])["mrr"] == 0.0


def test_matching_ignores_case_and_whitespace():
    assert is_correct("Form   HX-7\nmust be filed", ("form hx-7",))
    assert not is_correct("Form HX-8", ("Form HX-7",))
    assert first_correct_rank(["no", "yes the answer", "also"], ("the answer",)) == 2
    assert first_correct_rank(["no"], ("x",)) is None


def test_golden_set_is_well_formed_and_every_answer_exists_in_the_corpus():
    golden = load_golden(GOLDEN)
    assert len(golden) >= 15
    assert len({q.id for q in golden}) == len(golden)
    corpus = " ".join(p.read_text(encoding="utf-8") for p in CORPUS.iterdir())
    for q in golden:
        assert any(
            " ".join(e.split()).casefold() in " ".join(corpus.split()).casefold()
            for e in q.expected
        ), q.id


def test_evaluate_runs_all_variants_and_meets_a_basic_floor(settings, embedder):
    from rag.rerank import FakeReranker

    conn, vid = build_index(CORPUS, embedder, settings)
    result = evaluate(
        conn,
        vid,
        embedder,
        load_golden(GOLDEN),
        reranker=FakeReranker(),
        glossary=index_glossary(conn, vid),
    )
    assert set(result) == {v.name for v in ABLATION}
    assert result["hybrid"]["metrics"]["recall@5"] >= 0.9
    assert all(set(r["ranks"]) == {q.id for q in load_golden(GOLDEN)} for r in result.values())
    table = markdown_table(result)
    assert table.splitlines()[0].startswith("| Variant |") and "hybrid + rerank" in table
    conn.close()


def test_variants_that_need_a_reranker_are_skipped_without_one(settings, embedder):
    conn, vid = build_index(CORPUS, embedder, settings)
    result = evaluate(conn, vid, embedder, load_golden(GOLDEN))
    assert not any("rerank" in name for name in result)
    conn.close()


def test_hard_set_is_well_formed_and_every_answer_exists_in_the_corpus():
    golden = load_golden(ROOT / "sample_golden_hard.jsonl")
    assert len(golden) >= 25 and len({q.id for q in golden}) == len(golden)
    assert all(q.type for q in golden)
    corpus = " ".join(
        " ".join(p.read_text(encoding="utf-8").split()) for p in CORPUS.iterdir()
    ).casefold()
    for q in golden:
        assert any(" ".join(e.split()).casefold() in corpus for e in q.expected), q.id


def test_by_type_breakdown_and_table(settings, embedder):
    from rag.evaluation.retrieval import markdown_by_type
    from rag.rerank import FakeReranker

    conn, vid = build_index(CORPUS, embedder, settings)
    golden = load_golden(ROOT / "sample_golden_hard.jsonl")
    result = evaluate(
        conn, vid, embedder, golden, reranker=FakeReranker(), glossary=index_glossary(conn, vid)
    )
    types = set(result["hybrid"]["by_type"])
    assert {"acronym", "distractor", "numeric", "reworded", "messy", "acronym_indirect"} <= types
    assert "Recall@3 by question type" in markdown_by_type(result)
    conn.close()


@pytest.mark.slow
def test_real_models_rerank_and_glossary_help_on_the_hard_set(tmp_path, model_cache):
    from rag.config import Settings
    from rag.embed import FastEmbedder
    from rag.rerank import FastReranker

    settings = Settings(data_dir=tmp_path, _env_file=None)
    embedder = FastEmbedder("BAAI/bge-small-en-v1.5", model_cache)
    reranker = FastReranker("Xenova/ms-marco-MiniLM-L-12-v2", model_cache)
    conn, vid = build_index(CORPUS, embedder, settings)
    result = evaluate(
        conn,
        vid,
        embedder,
        load_golden(ROOT / "sample_golden_hard.jsonl"),
        reranker=reranker,
        glossary=index_glossary(conn, vid),
    )
    plain = result["hybrid"]["metrics"]
    full = result["hybrid + glossary + rerank"]["metrics"]
    assert full["mrr"] > plain["mrr"]
    assert full["recall@1"] > plain["recall@1"]
    assert (
        result["hybrid + glossary"]["by_type"]["acronym_indirect"]["recall@3"]
        >= result["hybrid"]["by_type"]["acronym_indirect"]["recall@3"]
    )
    conn.close()
