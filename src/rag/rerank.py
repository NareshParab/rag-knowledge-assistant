"""Cross-encoder reranking.

First-stage search (keyword + vector) is fast but compares the question and each passage
separately. A cross-encoder reads the question and one passage *together*, which is much more
accurate at telling a passage that merely mentions the topic from one that answers the question.
It is too slow to run over everything, so it only re-scores the few best candidates.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

from rag.retrieve_text import STOPWORDS


class Reranker(Protocol):
    model_id: str

    def score(self, query: str, texts: list[str]) -> list[float]:
        """One relevance score per text, in the same order. Higher is more relevant."""
        ...


class FastReranker:
    def __init__(self, model_name: str, cache_dir: Path | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_id = model_name
        self._model = TextCrossEncoder(
            model_name=model_name, cache_dir=str(cache_dir) if cache_dir else None
        )

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self._model.rerank(query, texts)]


_WORD = re.compile(r"[a-z0-9]+")


class FakeReranker:
    """Fraction of the question's content words found in the passage. Lexical; for tests only."""

    model_id = "fake-overlap"

    def score(self, query: str, texts: list[str]) -> list[float]:
        terms = {t for t in _WORD.findall(query.lower()) if t not in STOPWORDS}
        if not terms:
            return [0.0] * len(texts)
        out = []
        for text in texts:
            words = set(_WORD.findall(text.lower()))
            out.append(len(terms & words) / len(terms))
        return out


def make_reranker(kind: str, model_name: str, cache_dir: Path | None = None) -> Reranker | None:
    if kind == "none":
        return None
    if kind == "fake":
        return FakeReranker()
    return FastReranker(model_name, cache_dir)
