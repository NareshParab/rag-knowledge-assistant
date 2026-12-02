from __future__ import annotations

from pathlib import Path

import pytest

from rag.evaluation.retrieval import (
    build_index,
    evaluate,
    first_correct_rank,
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


def test_evaluate_runs_all_modes_and_meets_a_basic_floor(settings, embedder):
    conn, vid = build_index(CORPUS, embedder, settings)
    result = evaluate(conn, vid, embedder, load_golden(GOLDEN))
    assert set(result) == {"vector", "keyword", "hybrid"}
    assert result["hybrid"]["metrics"]["recall@5"] >= 0.9
    assert all(set(r["ranks"]) == {q.id for q in load_golden(GOLDEN)} for r in result.values())
    table = markdown_table(result)
    assert table.splitlines()[0].startswith("| Mode |") and "hybrid" in table
    conn.close()


@pytest.mark.slow
def test_real_model_hybrid_is_not_worse_than_vector_only(tmp_path):
    from rag.config import Settings
    from rag.embed import FastEmbedder

    settings = Settings(data_dir=tmp_path, _env_file=None)
    embedder = FastEmbedder("BAAI/bge-small-en-v1.5", tmp_path / "models")
    conn, vid = build_index(CORPUS, embedder, settings)
    result = evaluate(conn, vid, embedder, load_golden(GOLDEN))
    hybrid, vector = result["hybrid"]["metrics"], result["vector"]["metrics"]
    assert hybrid["recall@5"] >= 0.94
    assert hybrid["mrr"] >= vector["mrr"]
    conn.close()
