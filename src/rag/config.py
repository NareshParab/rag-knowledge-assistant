"""Settings, read from RAG_* environment variables or a local .env file (never committed)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")

    # Uploads
    max_upload_bytes: int = Field(default=25 * 1024 * 1024, ge=1024)
    max_docx_uncompressed_bytes: int = 200 * 1024 * 1024
    max_zip_entries: int = 3000

    # Embeddings
    embedder: Literal["fastembed", "fake"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Chunking (token counts are estimated at ~4 characters per token)
    chunk_target_tokens: int = Field(default=350, ge=50)
    chunk_max_tokens: int = Field(default=450, ge=80)
    chunk_overlap_tokens: int = Field(default=40, ge=0)
    chunk_min_tokens: int = Field(default=60, ge=1)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rag.sqlite3"

    @property
    def files_dir(self) -> Path:
        return self.data_dir / "files"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / "models"


@lru_cache
def get_settings() -> Settings:
    return Settings()
