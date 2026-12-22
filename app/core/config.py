"""Pydantic v2 runtime configuration for Groundline."""

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed environment settings with startup invariant validation."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="GROUNDLINE_",
        case_sensitive=False,
        extra="ignore",
    )

    env: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    # PostgreSQL + pgvector
    database_url: str = "postgresql://groundline:groundline@localhost:5432/groundline"
    db_pool_min_size: int = Field(default=2, ge=1, le=50)
    db_pool_max_size: int = Field(default=10, ge=1, le=100)
    db_statement_timeout_ms: int = Field(default=5000, ge=100, le=120_000)
    hnsw_ef_search: int = Field(default=64, ge=10, le=1000)

    # Model provider selection
    llm_provider: Literal["gemini", "openai_compatible"] = "gemini"
    embedding_provider: Literal["gemini", "openai_compatible"] = "gemini"

    # Official google-genai configuration
    gemini_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("GROUNDLINE_GEMINI_API_KEY", "GEMINI_API_KEY"),
    )
    gemini_generation_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_thinking_level: Literal["minimal", "low", "medium", "high"] = "low"

    # OpenAI-compatible configuration (OpenAI, vLLM, Ollama, LiteLLM, etc.)
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        validation_alias=AliasChoices("GROUNDLINE_OPENAI_BASE_URL", "OPENAI_BASE_URL"),
    )
    openai_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("GROUNDLINE_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    openai_generation_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # pgvector HNSW enforces <= 2000 dimensions for single-precision vector columns.
    embedding_dimensions: int = Field(default=768, ge=64, le=2000)

    # Heading-aware chunker defaults
    chunk_size: int = Field(default=900, ge=150, le=8000)
    chunk_overlap: int = Field(default=150, ge=0, le=2000)

    # Hybrid search & grounding defaults
    top_k: int = Field(default=5, ge=1, le=25)
    candidate_k: int = Field(default=25, ge=5, le=200)
    rrf_k: int = Field(default=60, ge=1, le=500)
    vector_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    lexical_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    min_rrf_score: float = Field(default=0.012, ge=0.0, le=2.0)
    min_vector_similarity: float = Field(default=0.65, ge=0.0, le=1.0)
    min_lexical_override_score: float = Field(default=0.25, ge=0.0, le=1.0)
    strict_citations: bool = True
    prompt_version: str = "v1"

    # Resilience & paths
    llm_timeout_seconds: float = Field(default=20.0, ge=1.0, le=300.0)
    llm_max_retries: int = Field(default=2, ge=1, le=8)
    eval_dataset_path: str = "eval/golden_set.jsonl"
    serve_frontend: bool = True
    frontend_dist_dir: str = "frontend/dist"

    @model_validator(mode="after")
    def _validate_invariants(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size")
        if self.db_pool_min_size > self.db_pool_max_size:
            raise ValueError("db_pool_min_size cannot exceed db_pool_max_size")
        if self.vector_weight == 0.0 and self.lexical_weight == 0.0:
            raise ValueError("At least one of vector_weight or lexical_weight must be positive")
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
