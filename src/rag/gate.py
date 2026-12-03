"""The evidence gate: if the best passage is not clearly relevant, say "not found" and do not call
the language model at all. Cheaper, faster and honest.

The threshold is data-driven, never guessed: `rag.evaluation.gate` sweeps it over answerable and
unanswerable questions. It lives in a scale that depends on the signal (reranker logits and cosine
similarity are not comparable), so each signal has its own threshold.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from rag.retrieve import Hit

Signal = Literal["rerank", "vector"]


@dataclass(frozen=True)
class Gate:
    signal: Signal
    threshold: float


def gate_value(hits: list[Hit], signal: Signal) -> float | None:
    values = [
        h.rerank_score if signal == "rerank" else h.vector_similarity
        for h in hits
        if (h.rerank_score if signal == "rerank" else h.vector_similarity) is not None
    ]
    return max(values) if values else None  # type: ignore[type-var]


def passes(hits: list[Hit], gate: Gate) -> tuple[bool, float | None]:
    value = gate_value(hits, gate.signal)
    return (value is not None and value >= gate.threshold), value
