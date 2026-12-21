"""Provider protocols and structured generation output models."""

from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from app.retrieval.models import RetrievedChunk


class CitationCandidate(BaseModel):
    """Single citation produced by the generator LLM prior to deterministic verification."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    quote: str = Field(default="")


class GroundedLLMResponse(BaseModel):
    """Structured JSON schema enforced on every generator LLM response."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "insufficient_context"]
    answer: str
    citations: list[CitationCandidate] = Field(default_factory=list)


class TokenUsage(BaseModel):
    """Normalized token accounting across Gemini and OpenAI-compatible backends."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class RawGenerationResult(BaseModel):
    """Provider output envelope returned before citation verification."""

    response: GroundedLLMResponse
    model_name: str
    generation_ms: float
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class EmbeddingProvider(Protocol):
    """Protocol for dense text embedding backends."""

    model_name: str
    dimensions: int

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"],
    ) -> list[list[float]]:
        """Generate normalized dense embedding vectors for one or more texts."""
        ...


class GenerationProvider(Protocol):
    """Protocol for structured JSON grounded answer generation backends."""

    model_name: str

    async def generate_grounded_answer(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
        prompt_version: str,
    ) -> RawGenerationResult:
        """Generate an answer grounded strictly in `chunks` matching `GroundedLLMResponse`."""
        ...
