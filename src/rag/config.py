"""Settings, read from RAG_* environment variables or a local .env file (never committed)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")

    # Uploads
    max_upload_bytes: int = Field(default=25 * 1024 * 1024, ge=1024)
    max_docx_uncompressed_bytes: int = 200 * 1024 * 1024
    max_zip_entries: int = 3000
    max_documents_per_version: int = Field(default=200, ge=1)
    max_json_bytes: int = Field(default=64 * 1024, ge=1024)  # any request that is not an upload

    # Access. Empty token = open (fine on 127.0.0.1); set one before exposing the app anywhere.
    api_token: SecretStr = SecretStr("")
    demo_mode: bool = False  # read-only: questions and search only, no uploads or changes
    cors_origins: str = ""  # comma-separated web addresses allowed to call the API; empty = none
    web_dir: Path = Path(__file__).resolve().parent / "web"  # the built interface, if present
    results_dir: Path = Path("eval/results")  # saved evaluation results the dashboard reads

    # Embeddings
    embedder: Literal["fastembed", "fake"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Reranking: a cross-encoder re-scores the best first-stage candidates.
    reranker: Literal["fastembed", "fake", "none"] = "fastembed"
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-12-v2"
    rerank_depth: int = Field(default=20, ge=1, le=100)

    # Entailment check: after the verifier, a small NLI model tests that the cited sentence
    # actually supports each claim (catches "required" vs "not required"). See rag.entail.
    entailment: Literal["onnx", "fake", "off"] = "onnx"
    entailment_model: str = "Xenova/nli-deberta-v3-xsmall"
    entailment_file: str = "onnx/model_quantized.onnx"
    # Remove a claim when the evidence *contradicts* it (contradiction >= this). The small NLI model
    # is reliable at this: a flipped claim scores ~1.0, true claims stay well below 0.5.
    entailment_contradiction_max: float = Field(default=0.85, ge=0.0, le=1.0)
    # Optional strict mode: also remove a claim the evidence does not *entail* (entailment below
    # this). Off (0) by default: on real model answers a small NLI model rates correct paraphrases
    # and inferences as "neutral", so strict mode removed about half of the correct claims.
    entailment_min: float = Field(default=0.0, ge=0.0, le=1.0)

    # Language model (any OpenAI-compatible API). Empty means "not configured".
    llm_base_url: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = ""

    # Answering
    answer_top_k: int = Field(default=8, ge=1, le=30)
    answer_max_evidence: int = Field(default=4, ge=1, le=12)
    answer_evidence_tokens: int = Field(default=1800, ge=200)  # budget for the evidence block
    # A question that asks about several things ("X and Y", "compare", "how does A relate to B")
    # needs passages from several places, so it gets a wider evidence block. Others are unchanged,
    # which keeps most questions cheap on a free token allowance.
    answer_wide_evidence: bool = True
    answer_wide_top_k: int = Field(default=12, ge=1, le=30)
    answer_wide_max_evidence: int = Field(default=6, ge=1, le=12)
    answer_wide_tokens: int = Field(default=2800, ge=200)
    debug_claims: bool = False  # evaluation only: show removed claims (never for live use)
    answer_max_tokens: int = Field(default=700, ge=100, le=4000)
    require_quote: bool = True
    # Evidence gate thresholds (see rag.gate). These defaults come from `python -m
    # rag.evaluation.gate` on the bundled synthetic set with bge-small-en-v1.5 and
    # ms-marco-MiniLM-L-12-v2: they keep ~97% of answerable questions and stop ~55% of off-topic
    # ones. Scores depend on the models and the documents, so recalibrate when either changes.
    gate_rerank_threshold: float = -5.0
    gate_vector_threshold: float = 0.62
    cache_ttl_days: int = Field(default=7, ge=0)
    ask_per_minute: int = Field(default=20, ge=0)  # per client address; 0 = unlimited
    llm_tokens_per_minute: int = Field(default=0, ge=0)  # provider cap for this process; 0 = off
    llm_reasoning_effort: Literal["", "low", "medium", "high"] = ""
    llm_fallback_base_url: str = ""
    llm_fallback_api_key: SecretStr = SecretStr("")
    llm_fallback_model: str = ""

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
