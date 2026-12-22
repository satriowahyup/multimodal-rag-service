"""Typed application configuration via Pydantic Settings."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

TENANT_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")

AppEnv = Literal["development", "staging", "production", "test"]
LogFormat = Literal["json", "console"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
StorageBackendType = Literal["local"]
LLMProviderType = Literal["gemini", "anthropic", "openai_compatible"]
EmbeddingProviderType = Literal["gemini", "openai_compatible"]


def _parse_string_sequence(value: Any) -> tuple[str, ...]:
    """Parse empty string, comma-separated string, JSON array, or sequence into a tuple."""
    if value is None:
        return ()
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return ()
        if raw.startswith("["):
            parsed = json.loads(raw)
            if not isinstance(parsed, list):
                raise ValueError("Expected a JSON array of strings.")
            return tuple(str(item).strip() for item in parsed if str(item).strip())
        return tuple(part.strip() for part in raw.split(",") if part.strip())
    if isinstance(value, (list, tuple, set)):
        return tuple(str(item).strip() for item in value if str(item).strip())
    raise ValueError(f"Cannot parse sequence value from type {type(value).__name__}.")


class Settings(BaseSettings):
    """Central runtime configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Application & Server ---
    app_name: str = Field(default="multimodal-rag-service", min_length=1)
    app_env: AppEnv = "development"
    app_version: str = Field(default="0.1.0", min_length=1)
    debug: bool = False
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: LogLevel = "INFO"
    log_format: LogFormat = "json"
    cors_origins: Annotated[tuple[str, ...], NoDecode] = (
        "http://localhost:5173",
        "http://localhost:3000",
    )

    # --- Security & Multi-Tenancy ---
    api_keys: Annotated[tuple[str, ...], NoDecode] = Field(default=(), repr=False)
    default_tenant_id: str = Field(default="default", min_length=1, max_length=128)

    # --- Database (PostgreSQL 17 + pgvector) ---
    database_url: str = Field(
        default="postgresql+asyncpg://rag_user:rag_password@localhost:5432/multimodal_rag",
        min_length=1,
    )
    db_pool_size: int = Field(default=10, ge=1, le=100)
    db_max_overflow: int = Field(default=20, ge=0, le=200)
    db_echo: bool = False

    # --- Storage Backend ---
    storage_backend: StorageBackendType = "local"
    storage_local_root: Path = Path("./storage_data")
    max_upload_size_mb: int = Field(default=50, ge=1, le=500)

    # --- Multi-Provider LLM & Embedding ---
    llm_provider: LLMProviderType = "gemini"
    llm_model: str = Field(default="gemini-4-hydrogen", min_length=1)
    caption_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    rerank_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)

    embedding_provider: EmbeddingProviderType = "gemini"
    embedding_model: str = Field(default="gemini-embedding-2", min_length=1)
    embedding_dimensions: int = Field(default=1536, ge=128, le=2000)

    gemini_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    anthropic_base_url: str = "https://api.anthropic.com"
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_compat_supports_vision: bool = True

    # --- Upstream Resilience & Retry Policy ---
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    llm_retry_max_attempts: int = Field(default=3, ge=1, le=10)
    llm_retry_base_delay_seconds: float = Field(default=0.5, gt=0.0, le=30.0)
    llm_retry_max_delay_seconds: float = Field(default=8.0, gt=0.0, le=120.0)

    # --- Document Ingestion & Zero-GPU Scanned-Page VLM Fallback ---
    ingestion_max_concurrency: int = Field(default=4, ge=1, le=32)
    enable_scanned_page_vlm_fallback: bool = True
    max_scanned_pages_per_doc: int = Field(default=15, ge=0, le=200)
    visual_min_width_px: int = Field(default=150, ge=16)
    visual_min_height_px: int = Field(default=150, ge=16)
    visual_max_image_side_px: int = Field(default=1600, ge=256, le=4096)
    chunk_target_tokens: int = Field(default=450, ge=50, le=4000)
    chunk_max_tokens: int = Field(default=800, ge=100, le=8000)
    chunk_overlap_tokens: int = Field(default=64, ge=0, le=1000)
    table_max_intact_tokens: int = Field(default=2000, ge=200, le=16000)

    # --- Hybrid Retrieval, Reranking, Abstention & Budget Guards ---
    retrieval_top_k_vector: int = Field(default=30, ge=1, le=200)
    retrieval_top_k_fts: int = Field(default=30, ge=1, le=200)
    retrieval_top_k: int = Field(default=20, ge=1, le=100)
    retrieval_top_n: int = Field(default=5, ge=1, le=50)
    retrieval_rrf_k: int = Field(default=60, ge=1, le=1000)
    retrieval_vector_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    retrieval_fts_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    hnsw_ef_search: int = Field(default=64, ge=1, le=1000)
    abstention_rerank_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    abstention_vector_threshold: float = Field(default=0.32, ge=0.0, le=1.0)
    abstention_fts_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    max_context_tokens: int = Field(default=6000, ge=256, le=128000)
    max_attached_images: int = Field(default=3, ge=0, le=10)
    max_inline_image_bytes: int = Field(default=15 * 1024 * 1024, ge=1024, le=20 * 1024 * 1024)

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("api_keys", "cors_origins", mode="before")
    @classmethod
    def _parse_sequences(cls, value: Any) -> tuple[str, ...]:
        return _parse_string_sequence(value)

    @field_validator("gemini_api_key", "anthropic_api_key", "openai_api_key", mode="before")
    @classmethod
    def _empty_secret_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("default_tenant_id")
    @classmethod
    def _validate_default_tenant_id(cls, value: str) -> str:
        if not TENANT_ID_PATTERN.fullmatch(value):
            raise ValueError("default_tenant_id must match ^[a-zA-Z0-9_-]{1,128}$.")
        return value

    @field_validator("database_url")
    @classmethod
    def _validate_database_url(cls, value: str) -> str:
        if not value.startswith("postgresql+asyncpg://"):
            raise ValueError(
                "database_url must use the async PostgreSQL driver scheme 'postgresql+asyncpg://'."
            )
        return value

    @model_validator(mode="after")
    def _validate_cross_field_invariants(self) -> Settings:
        if self.chunk_overlap_tokens >= self.chunk_target_tokens:
            raise ValueError("chunk_overlap_tokens must be strictly less than chunk_target_tokens.")
        if self.chunk_target_tokens > self.chunk_max_tokens:
            raise ValueError("chunk_target_tokens must be less than or equal to chunk_max_tokens.")
        if self.retrieval_top_n > self.retrieval_top_k:
            raise ValueError("retrieval_top_n must be less than or equal to retrieval_top_k.")
        if self.llm_retry_base_delay_seconds > self.llm_retry_max_delay_seconds:
            raise ValueError("llm_retry_base_delay_seconds must be <= llm_retry_max_delay_seconds.")
        if (self.retrieval_vector_weight + self.retrieval_fts_weight) <= 0.0:
            raise ValueError(
                "retrieval_vector_weight + retrieval_fts_weight must be greater than 0."
            )
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum allowed upload payload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def auth_enabled(self) -> bool:
        """Whether optional X-API-Key / Bearer authentication is enforced on `/v1/*`."""
        return bool(self.api_keys)

    def active_config_summary(self) -> dict[str, Any]:
        """Non-sensitive active configuration exposed by `GET /health`."""
        return {
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "embedding_provider": self.embedding_provider,
            "embedding_model": self.embedding_model,
            "embedding_dimensions": self.embedding_dimensions,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
