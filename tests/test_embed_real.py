"""Uses the real embedding model. Run with: uv run pytest -m slow"""

from __future__ import annotations

import math

import pytest

pytestmark = pytest.mark.slow


def cos(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    from rag.embed import FastEmbedder

    return FastEmbedder("BAAI/bge-small-en-v1.5", tmp_path_factory.mktemp("models"))


def test_dimensions_and_normalisation(real):
    v = real.embed_query("carbon border adjustment")
    assert real.dim == len(v) == 384
    assert math.isclose(sum(x * x for x in v), 1.0, abs_tol=1e-3)


def test_semantic_ordering(real):
    q = real.embed_query("Who has to verify the emissions reports?")
    docs = real.embed_documents(
        [
            "Reports are checked by an accredited, independent verifier.",
            "Boil the pasta for ten minutes in salted water.",
        ]
    )
    assert cos(q, docs[0]) > cos(q, docs[1]) + 0.1
