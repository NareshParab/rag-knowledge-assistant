from __future__ import annotations

from pathlib import Path

import pytest

from rag.evaluation.gate import BLOCKABLE, Signal, collect_signals, recommend_single, report, sweep
from rag.evaluation.retrieval import build_index, index_glossary, load_golden
from rag.rerank import FakeReranker

ROOT = Path(__file__).parent.parent / "eval"


def test_sweep_finds_a_clean_separation_and_centres_the_cut():
    t, rows = sweep([5.0, 6.0, 7.0], [-3.0, -2.0, 0.0])
    assert 0.0 < t < 5.0 and t == pytest.approx(2.5)
    best = max(rows, key=lambda r: r[3])
    assert best[1] == 1.0 and best[2] == 1.0 and best[3] == 1.0


def test_sweep_with_overlap_balances_the_two_errors():
    answerable = [1.0, 2.0, 3.0, 4.0]
    unanswerable = [0.0, 0.5, 2.5, 3.5]
    t, rows = sweep(answerable, unanswerable)
    keep = sum(v >= t for v in answerable) / 4
    block = sum(v < t for v in unanswerable) / 4
    assert (keep + block) / 2 == max(r[3] for r in rows)


def test_protecting_answerable_questions_first():
    answerable = [float(x) for x in range(1, 21)]  # 1..20
    unanswerable = [0.5, 1.5, 5.5, 18.0]
    t, keep, block = recommend_single(answerable, unanswerable, min_keep=0.95)
    assert keep >= 0.95 and t < 2.0  # at most one answerable question may be refused
    assert block == 0.5  # 0.5 and 1.5 are below the cut; 5.5 and 18.0 are not
    t100, keep100, _ = recommend_single(answerable, unanswerable, min_keep=1.0)
    assert keep100 == 1.0 and t100 < 1.0


def test_signals_come_from_the_same_retrieval_as_the_answer_pipeline(settings, embedder):
    conn, vid = build_index(ROOT / "sample_corpus", embedder, settings)
    glossary = index_glossary(conn, vid)
    sa = collect_signals(
        conn,
        vid,
        embedder,
        FakeReranker(),
        glossary,
        load_golden(ROOT / "sample_golden_hard.jsonl"),
    )
    su = collect_signals(
        conn,
        vid,
        embedder,
        FakeReranker(),
        glossary,
        load_golden(ROOT / "sample_golden_abstain.jsonl"),
    )
    assert len(sa) == 30 and len(su) == 19 and all(s.vector is not None for s in sa + su)
    unrelated = [s.rerank for s in su if s.type == "unrelated"]
    answerable = [s.rerank for s in sa]
    assert max(unrelated) < sum(answerable) / len(
        answerable
    )  # off-topic scores below the typical answerable one
    text = report(sa, su, "rerank")
    assert "Recommended threshold" in text and "keep at least 95%" in text
    conn.close()


def test_abstain_set_is_well_formed():
    qs = load_golden(ROOT / "sample_golden_abstain.jsonl")
    assert {q.type for q in qs} == {"not_in_docs", "near_miss", "unrelated"}
    assert len({q.id for q in qs}) == len(qs) and all(q.expected == () for q in qs)
    assert set(BLOCKABLE) == {"not_in_docs", "unrelated"}


def test_signal_dataclass():
    assert Signal("N01", "unrelated", None, 0.4).rerank is None
