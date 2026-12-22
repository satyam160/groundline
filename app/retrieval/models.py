"""Data models for hybrid retrieval, RRF breakdowns, and refusal decisions."""

from pydantic import BaseModel, ConfigDict, Field


class RetrievalConfig(BaseModel):
    """Per-query or per-eval retrieval parameters."""

    model_config = ConfigDict(frozen=True)

    top_k: int = Field(default=5, ge=1, le=25)
    candidate_k: int = Field(default=25, ge=5, le=200)
    rrf_k: int = Field(default=60, ge=1, le=500)
    vector_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    lexical_weight: float = Field(default=1.0, ge=0.0, le=10.0)
    min_rrf_score: float = Field(default=0.012, ge=0.0, le=2.0)
    min_vector_similarity: float = Field(default=0.65, ge=0.0, le=1.0)
    min_lexical_override_score: float = Field(default=0.25, ge=0.0, le=1.0)


class RetrievedChunk(BaseModel):
    """Single retrieved chunk with rank and score breakdown across retrievers."""

    chunk_id: str
    document_id: int
    source_uri: str
    document_title: str
    chunk_index: int
    heading: str
    content: str
    vector_rank: int | None
    vector_similarity: float
    lexical_rank: int | None
    lexical_score: float
    rrf_score: float


class RefusalDecision(BaseModel):
    """Result of pre-generation retrieval threshold evaluation."""

    should_refuse: bool
    reason: str | None = None
    max_rrf_score: float
    max_vector_similarity: float
    max_lexical_score: float


class RetrievalResult(BaseModel):
    """Complete retrieval output including chunks, refusal check, and timing."""

    chunks: list[RetrievedChunk]
    refusal: RefusalDecision
    retrieval_ms: float
