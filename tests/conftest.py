from __future__ import annotations

import os
from pathlib import Path

import pytest

from rag.config import Settings
from rag.db import open_db
from rag.embed import FakeEmbedder


@pytest.fixture(autouse=True)
def _no_model_downloads(monkeypatch):
    """Fast tests do not run the entailment check unless they ask for it (fake) or the real one (slow)."""
    monkeypatch.setenv("RAG_ENTAILMENT", "off")


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path / "data", embedder="fake", entailment="off", _env_file=None)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def conn(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    c = open_db(settings.db_path)
    yield c
    c.close()


@pytest.fixture(scope="session")
def model_cache() -> Path:
    """Where slow tests keep downloaded models. CI caches this folder between runs."""
    return Path(os.environ.get("RAG_TEST_MODEL_CACHE", Path.home() / ".cache" / "rag-test-models"))
