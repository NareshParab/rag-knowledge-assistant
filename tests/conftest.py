from __future__ import annotations

import pytest

from rag.config import Settings
from rag.db import open_db
from rag.embed import FakeEmbedder


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path / "data", embedder="fake", _env_file=None)


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def conn(settings):
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    c = open_db(settings.db_path)
    yield c
    c.close()
