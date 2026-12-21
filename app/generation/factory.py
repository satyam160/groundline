"""Provider factory constructing embedding and generation backends from Settings."""

from app.core.config import Settings
from app.generation.base import EmbeddingProvider, GenerationProvider
from app.generation.gemini_provider import GeminiEmbeddingProvider, GeminiGenerationProvider
from app.generation.openai_provider import (
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleGenerationProvider,
)


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate configured embedding provider."""
    if settings.embedding_provider == "openai_compatible":
        return OpenAICompatibleEmbeddingProvider(settings)
    return GeminiEmbeddingProvider(settings)


def build_generation_provider(settings: Settings) -> GenerationProvider:
    """Instantiate configured structured generation provider."""
    if settings.llm_provider == "openai_compatible":
        return OpenAICompatibleGenerationProvider(settings)
    return GeminiGenerationProvider(settings)
