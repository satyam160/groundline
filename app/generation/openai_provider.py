"""OpenAI-compatible HTTP provider for embeddings and structured JSON chat completions."""

import json
import logging
import re
import time
from typing import Any, Literal

import httpx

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

_CODE_FENCE_JSON_RE = re.compile(r"^```(?:json)?\s*\n(.*)\n```$", re.DOTALL | re.IGNORECASE)


def _ensure_openai_key(api_key: str) -> str:
    if not api_key.strip():
        raise ConfigurationError(
            "GROUNDLINE_OPENAI_API_KEY (or OPENAI_API_KEY) is not configured "
            "for OpenAI-compatible provider."
        )
    return api_key.strip()


def _strip_json_fences(raw: str) -> str:
    trimmed = raw.strip()
    match = _CODE_FENCE_JSON_RE.match(trimmed)
    return match.group(1).strip() if match else trimmed


async def _post_json(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> dict[str, Any]:
    try:
        resp = await client.post(url, headers=headers, json=payload)
    except (httpx.TimeoutException, httpx.NetworkError) as exc:
        raise RetryableProviderError(f"OpenAI-compatible HTTP transport error: {exc}") from exc

    if resp.status_code in (408, 429, 500, 502, 503, 504):
        raise RetryableProviderError(
            f"OpenAI-compatible endpoint HTTP {resp.status_code}: {resp.text[:300]}"
        )
    if resp.status_code >= 400:
        raise UpstreamProviderError(
            f"OpenAI-compatible endpoint HTTP {resp.status_code}: {resp.text[:300]}"
        )
    try:
        data = resp.json()
    except ValueError as exc:
        raise UpstreamProviderError(f"Invalid JSON from OpenAI-compatible endpoint: {exc}") from exc
    if not isinstance(data, dict):
        raise UpstreamProviderError("Expected JSON object from OpenAI-compatible endpoint.")
    return data


class OpenAICompatibleEmbeddingProvider(EmbeddingProvider):
    """Calls /embeddings on OpenAI or any OpenAI-compatible inference server."""

    def __init__(self, settings: Settings, *, http_client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._base_url = settings.openai_base_url.rstrip("/")
        self.model_name = settings.openai_embedding_model
        self.dimensions = settings.embedding_dimensions
        self._http_client = http_client

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"],
    ) -> list[list[float]]:
        del task_type
        if not texts:
            return []

        api_key = _ensure_openai_key(self._settings.openai_api_key)
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        url = f"{self._base_url}/embeddings"

        async def _run_request(client: httpx.AsyncClient) -> list[list[float]]:
            payload: dict[str, Any] = {
                "model": self.model_name,
                "input": texts,
                "dimensions": self.dimensions,
            }

            async def _attempt() -> dict[str, Any]:
                return await _post_json(client, url, headers=headers, payload=payload)

            data = await retry_async(
                _attempt,
                operation_name=f"openai.embeddings({self.model_name})",
                max_attempts=self._settings.llm_max_retries,
                timeout_seconds=self._settings.llm_timeout_seconds,
            )
            items = sorted(data.get("data", []), key=lambda item: int(item["index"]))
            if len(items) != len(texts):
                raise UpstreamProviderError(
                    f"Expected {len(texts)} embeddings from {self.model_name}, got {len(items)}."
                )
            vectors: list[list[float]] = []
            for item in items:
                vec = [float(v) for v in item["embedding"]]
                if len(vec) != self.dimensions:
                    raise UpstreamProviderError(
                        f"Embedding dimension mismatch: expected {self.dimensions}, got {len(vec)}."
                    )
                vectors.append(vec)
            return vectors

        if self._http_client is not None:
            return await _run_request(self._http_client)
        async with httpx.AsyncClient(timeout=self._settings.llm_timeout_seconds) as client:
            return await _run_request(client)


class OpenAICompatibleGenerationProvider(GenerationProvider):
    """Calls /chat/completions with JSON schema enforcement on OpenAI-compatible servers."""

    def __init__(self, settings: Settings, *, http_client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._base_url = settings.openai_base_url.rstrip("/")
        self.model_name = settings.openai_generation_model
        self._http_client = http_client

    async def generate_grounded_answer(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
        prompt_version: str,
    ) -> RawGenerationResult:
        api_key = _ensure_openai_key(self._settings.openai_api_key)
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        url = f"{self._base_url}/chat/completions"

        system_instruction, user_input = build_rag_prompt(
            query=query,
            chunks=chunks,
            prompt_version=prompt_version,
        )
        schema = GroundedLLMResponse.model_json_schema()
        schema["additionalProperties"] = False
        if "$defs" in schema:
            for def_schema in schema["$defs"].values():
                if isinstance(def_schema, dict) and def_schema.get("type") == "object":
                    def_schema["additionalProperties"] = False

        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_input},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "grounded_rag_response",
                    "strict": True,
                    "schema": schema,
                },
            },
        }

        started = time.perf_counter()

        async def _run_request(client: httpx.AsyncClient) -> dict[str, Any]:
            async def _attempt() -> dict[str, Any]:
                return await _post_json(client, url, headers=headers, payload=payload)

            return await retry_async(
                _attempt,
                operation_name=f"openai.chat.completions({self.model_name})",
                max_attempts=self._settings.llm_max_retries,
                timeout_seconds=self._settings.llm_timeout_seconds,
            )

        if self._http_client is not None:
            data = await _run_request(self._http_client)
        else:
            async with httpx.AsyncClient(timeout=self._settings.llm_timeout_seconds) as client:
                data = await _run_request(client)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        try:
            content_raw = str(data["choices"][0]["message"]["content"])
            cleaned = _strip_json_fences(content_raw)
            parsed = GroundedLLMResponse.model_validate(json.loads(cleaned))
        except Exception as exc:
            raise UpstreamProviderError(
                f"OpenAI-compatible response failed structured schema validation: {exc}"
            ) from exc

        raw_usage = data.get("usage", {})
        usage = TokenUsage(
            input_tokens=int(raw_usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(raw_usage.get("completion_tokens", 0) or 0),
            total_tokens=int(raw_usage.get("total_tokens", 0) or 0),
        )
        return RawGenerationResult(
            response=parsed,
            model_name=self.model_name,
            generation_ms=elapsed_ms,
            token_usage=usage,
        )
