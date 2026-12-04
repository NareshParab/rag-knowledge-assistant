"""Embedding models behind one small interface.

`FastEmbedder` runs a real model on CPU (ONNX, no PyTorch). `FakeEmbedder` is a deterministic
hashed bag of words for fast tests; it is lexical, not semantic, and never used in production.
"""

from __future__ import annotations

import math
import re
import zlib
from pathlib import Path
from typing import Protocol

# BGE retrieval models expect this instruction in front of *queries* (not documents).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    model_id: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedder:
    def __init__(self, model_name: str, cache_dir: Path | None = None) -> None:
        from fastembed import TextEmbedding

        self.model_id = model_name
        self._model = TextEmbedding(
            model_name=model_name, cache_dir=str(cache_dir) if cache_dir else None
        )
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))
        self._query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.embed([self._query_prefix + text]))).tolist()


_WORD = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    """Hashed word counts: cosine similarity tracks shared words. Deterministic, lexical only."""

    model_id = "fake-hash-256"
    dim = 256

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for w in _WORD.findall(text.lower()):
            v[zlib.crc32(w.encode()) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def make_embedder(kind: str, model_name: str, cache_dir: Path | None = None) -> Embedder:
    if kind == "fake":
        return FakeEmbedder()
    return FastEmbedder(model_name, cache_dir)
