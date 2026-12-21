"""Pydantic v2 API schemas for health, ingestion, query, and evaluation endpoints."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.config import Settings
from app.retrieval.models import RetrievalConfig


class HealthResponse(BaseModel):
    """Service readiness payload verifying PostgreSQL and pgvector extension status."""

    status: Literal["ok"]
    database: Literal["connected"]
    pgvector: bool
    llm_provider: str
    embedding_provider: str
    embedding_dimensions: int


class IngestDocumentItem(BaseModel):
    """Single inline document submitted to POST /api/v1/ingest."""

    model_config = ConfigDict(extra="forbid")

    source_uri: str = Field(min_length=1, max_length=512)
    title: str | None = Field(default=None, max_length=300)
    content: str = Field(min_length=1)
    source_type: Literal["markdown", "text"] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    """Batch ingestion request accepting inline documents or a workspace directory path."""

    model_config = ConfigDict(extra="forbid")

    documents: list[IngestDocumentItem] | None = None
    directory_path: str | None = None
    chunk_size: int | None = Field(default=None, ge=150, le=8000)
    chunk_overlap: int | None = Field(default=None, ge=0, le=2000)

    @model_validator(mode="after")
    def _validate_target(self) -> "IngestRequest":
        if not self.documents and not self.directory_path:
            raise ValueError("Provide either non-empty `documents` or `directory_path`.")
        if self.documents and self.directory_path:
            raise ValueError("Provide either `documents` or `directory_path`, not both.")
        if (
            self.chunk_size is not None
            and self.chunk_overlap is not None
            and self.chunk_overlap >= self.chunk_size
        ):
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")
        return self


class IngestDocumentResultSchema(BaseModel):
    """Per-document deduplication and embedding result."""

    document_id: int
    source_uri: str
    title: str
    status: Literal["ingested", "updated", "skipped"]
    doc_sha256: str
    total_chunks: int
    embedded_chunks: int
    reused_chunks: int


class IngestResponse(BaseModel):
    """Aggregated ingestion summary across submitted documents."""

    total_documents: int
    ingested_count: int
    updated_count: int
    skipped_count: int
    embedded_chunks: int
    reused_chunks: int
    results: list[IngestDocumentResultSchema]


class DocumentSummarySchema(BaseModel):
    """Document metadata entry returned by GET /api/v1/documents."""

    id: int
    source_uri: str
    title: str
    source_type: str
    doc_sha256: str
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    updated_at: str


class QueryRequest(BaseModel):
    """Grounded documentation query payload with optional retrieval/prompt overrides."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=25)
    candidate_k: int | None = Field(default=None, ge=5, le=200)
    rrf_k: int | None = Field(default=None, ge=1, le=500)
    vector_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    lexical_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    min_rrf_score: float | None = Field(default=None, ge=0.0, le=2.0)
    min_vector_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    min_lexical_override_score: float | None = Field(default=None, ge=0.0, le=1.0)
    prompt_version: str | None = Field(default=None, min_length=1, max_length=32)
    strict_citations: bool | None = None

    def to_retrieval_config(self, settings: Settings) -> RetrievalConfig:
        """Merge explicit per-request overrides with configured defaults."""
        return RetrievalConfig(
            top_k=self.top_k if self.top_k is not None else settings.top_k,
            candidate_k=self.candidate_k if self.candidate_k is not None else settings.candidate_k,
            rrf_k=self.rrf_k if self.rrf_k is not None else settings.rrf_k,
            vector_weight=(
                self.vector_weight if self.vector_weight is not None else settings.vector_weight
            ),
            lexical_weight=(
                self.lexical_weight if self.lexical_weight is not None else settings.lexical_weight
            ),
            min_rrf_score=(
                self.min_rrf_score if self.min_rrf_score is not None else settings.min_rrf_score
            ),
            min_vector_similarity=(
                self.min_vector_similarity
                if self.min_vector_similarity is not None
                else settings.min_vector_similarity
            ),
            min_lexical_override_score=(
                self.min_lexical_override_score
                if self.min_lexical_override_score is not None
                else settings.min_lexical_override_score
            ),
        )


class EvalRunRequest(BaseModel):
    """Trigger payload for POST /api/v1/evals/run."""

    model_config = ConfigDict(extra="forbid")

    run_name: str = Field(min_length=1, max_length=120)
    dataset_path: str | None = Field(default=None, max_length=300)
    prompt_version: str | None = Field(default=None, min_length=1, max_length=32)
    top_k: int | None = Field(default=None, ge=1, le=25)
    candidate_k: int | None = Field(default=None, ge=5, le=200)
    rrf_k: int | None = Field(default=None, ge=1, le=500)
    vector_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    lexical_weight: float | None = Field(default=None, ge=0.0, le=10.0)
    min_rrf_score: float | None = Field(default=None, ge=0.0, le=2.0)
    min_vector_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    min_lexical_override_score: float | None = Field(default=None, ge=0.0, le=1.0)
    strict_citations: bool | None = None

    def to_retrieval_config(self, settings: Settings) -> RetrievalConfig:
        """Merge explicit eval overrides with configured defaults."""
        return RetrievalConfig(
            top_k=self.top_k if self.top_k is not None else settings.top_k,
            candidate_k=self.candidate_k if self.candidate_k is not None else settings.candidate_k,
            rrf_k=self.rrf_k if self.rrf_k is not None else settings.rrf_k,
            vector_weight=(
                self.vector_weight if self.vector_weight is not None else settings.vector_weight
            ),
            lexical_weight=(
                self.lexical_weight if self.lexical_weight is not None else settings.lexical_weight
            ),
            min_rrf_score=(
                self.min_rrf_score if self.min_rrf_score is not None else settings.min_rrf_score
            ),
            min_vector_similarity=(
                self.min_vector_similarity
                if self.min_vector_similarity is not None
                else settings.min_vector_similarity
            ),
            min_lexical_override_score=(
                self.min_lexical_override_score
                if self.min_lexical_override_score is not None
                else settings.min_lexical_override_score
            ),
        )
