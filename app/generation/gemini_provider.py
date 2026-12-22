"""Official google-genai SDK adapters for embeddings and Interactions structured JSON."""

import logging
import time
from typing import Any, Literal

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.core.config import Settings
from app.core.exceptions import ConfigurationError, UpstreamProviderError
from app.core.retry import RetryableProviderError, retry_async
from app.generation.base import (
    EmbeddingProvider,
    GenerationProvider,
    GroundedLLMResponse,
    RawGenerationResult,
    TokenUsage,
)
from app.generation.prompts import build_rag_prompt
from app.retrieval.models import RetrievedChunk

logger = logging.getLogger(__name__)

_EMBED_BATCH_SIZE = 32


def _ensure_gemini_key(api_key: str) -> str:
    if not api_key.strip():
        raise ConfigurationError(
            "GEMINI_API_KEY (or GROUNDLINE_GEMINI_API_KEY) is not configured for Gemini provider."
        )
    return api_key.strip()


def _build_genai_client(api_key: str, timeout_seconds: float) -> genai.Client:
    # Disable internal SDK retries so retry_async controls backoff/timeouts without double-stacking.
    return genai.Client(
        api_key=api_key,
        http_options={
            "retry_options": {"attempts": 1},
            "timeout": max(1000, int(timeout_seconds * 1000)),
        },
    )


def _map_gemini_exception(exc: Exception) -> Exception:
    if isinstance(exc, genai_errors.APIError):
        status = getattr(exc, "code", None)
        if status in (408, 429, 500, 502, 503, 504):
            return RetryableProviderError(f"Gemini API HTTP {status}: {exc}")
        return UpstreamProviderError(f"Gemini API HTTP {status}: {exc}")
    if isinstance(exc, (httpx.TimeoutException, httpx.NetworkError)):
        return RetryableProviderError(f"Gemini network failure: {exc}")
    return UpstreamProviderError(f"Gemini provider error: {exc}")


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Generates dense document and query embeddings via google-genai."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.model_name = settings.gemini_embedding_model
        self.dimensions = settings.embedding_dimensions
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if self._client is None:
            key = _ensure_gemini_key(self._settings.gemini_api_key)
            self._client = _build_genai_client(key, self._settings.llm_timeout_seconds)
        return self._client

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"],
    ) -> list[list[float]]:
        if not texts:
            return []

        client = self._get_client()
        vectors: list[list[float]] = []

        for offset in range(0, len(texts), _EMBED_BATCH_SIZE):
            batch = texts[offset : offset + _EMBED_BATCH_SIZE]

            async def _call_batch(batch_items: list[str] = batch) -> list[list[float]]:
                try:
                    response = await client.aio.models.embed_content(
                        model=self.model_name,
                        contents=batch_items,
                        config=genai_types.EmbedContentConfig(
                            output_dimensionality=self.dimensions,
                            task_type=task_type,
                        ),
                    )
                except Exception as exc:
                    raise _map_gemini_exception(exc) from exc

                embeddings = response.embeddings or []
                if len(embeddings) != len(batch_items):
                    raise UpstreamProviderError(
                        f"Expected {len(batch_items)} embeddings from {self.model_name}, "
                        f"got {len(embeddings)}."
                    )
                parsed: list[list[float]] = []
                for item in embeddings:
                    vals = list(item.values or [])
                    if len(vals) != self.dimensions:
                        raise UpstreamProviderError(
                            f"Embedding dimension mismatch: expected {self.dimensions}, "
                            f"got {len(vals)}."
                        )
                    parsed.append([float(v) for v in vals])
                return parsed

            batch_vectors = await retry_async(
                _call_batch,
                operation_name=f"gemini.embed_content({self.model_name})",
                max_attempts=self._settings.llm_max_retries,
                timeout_seconds=self._settings.llm_timeout_seconds,
            )
            vectors.extend(batch_vectors)

        return vectors


class GeminiGenerationProvider(GenerationProvider):
    """Generates structured JSON grounded answers via google-genai Interactions API."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.model_name = settings.gemini_generation_model
        self._client: genai.Client | None = None

    def _get_client(self) -> genai.Client:
        if self._client is None:
            key = _ensure_gemini_key(self._settings.gemini_api_key)
            self._client = _build_genai_client(key, self._settings.llm_timeout_seconds)
        return self._client

    async def generate_grounded_answer(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
        prompt_version: str,
    ) -> RawGenerationResult:
        client = self._get_client()
        system_instruction, user_input = build_rag_prompt(
            query=query,
            chunks=chunks,
            prompt_version=prompt_version,
        )
        schema = GroundedLLMResponse.model_json_schema()

        started = time.perf_counter()

        async def _call_model() -> Any:
            try:
                generation_config: dict[str, Any] = {}
                if self.model_name.startswith("gemini-4"):
                    thinking = self._settings.gemini_thinking_level
                    generation_config["thinking_level"] = (
                        "low" if thinking == "minimal" else thinking
                    )
                elif self.model_name.startswith("gemini-3"):
                    generation_config["thinking_level"] = "minimal"

                return await client.aio.interactions.create(
                    model=self.model_name,
                    system_instruction=system_instruction,
                    input=user_input,
                    store=False,
                    automatic_continuation=False,
                    timeout=self._settings.llm_timeout_seconds,
                    generation_config=generation_config or None,
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                )
            except Exception as exc:
                raise _map_gemini_exception(exc) from exc

        interaction = await retry_async(
            _call_model,
            operation_name=f"gemini.interactions.create({self.model_name})",
            max_attempts=self._settings.llm_max_retries,
            timeout_seconds=self._settings.llm_timeout_seconds,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        raw_text = (interaction.output_text or "").strip()
        if not raw_text:
            raise UpstreamProviderError("Gemini Interactions API returned an empty output_text.")
        try:
            parsed = GroundedLLMResponse.model_validate_json(raw_text)
        except Exception as exc:
            raise UpstreamProviderError(
                f"Gemini structured output failed schema validation: {exc}"
            ) from exc

        usage_obj = getattr(interaction, "usage", None)
        usage = TokenUsage(
            input_tokens=int(getattr(usage_obj, "total_input_tokens", 0) or 0),
            output_tokens=int(getattr(usage_obj, "total_output_tokens", 0) or 0),
            total_tokens=int(getattr(usage_obj, "total_tokens", 0) or 0),
        )
        return RawGenerationResult(
            response=parsed,
            model_name=self.model_name,
            generation_ms=elapsed_ms,
            token_usage=usage,
        )
