"""Unit tests for query pipeline short-circuit refusal, retry/timeout, and OpenAI adapter."""

import json
from typing import Any

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import UpstreamTimeoutError
from app.core.retry import RetryableProviderError, retry_async
from app.generation.base import (
    CitationCandidate,
    GroundedLLMResponse,
    RawGenerationResult,
    TokenUsage,
)
from app.generation.openai_provider import (
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleGenerationProvider,
)
from app.generation.query_service import QueryService
from app.retrieval.models import RefusalDecision, RetrievalConfig, RetrievalResult, RetrievedChunk


class _StubRetriever:
    def __init__(self, result: RetrievalResult) -> None:
        self._result = result

    async def retrieve(
        self,
        query: str,
        *,
        config: RetrievalConfig | None = None,
    ) -> RetrievalResult:
        del query, config
        return self._result


class _CountingGenerator:
    model_name = "stub-model"

    def __init__(self, response: GroundedLLMResponse) -> None:
        self.calls = 0
        self._response = response

    async def generate_grounded_answer(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
        prompt_version: str,
    ) -> RawGenerationResult:
        del query, chunks, prompt_version
        self.calls += 1
        return RawGenerationResult(
            response=self._response,
            model_name=self.model_name,
            generation_ms=12.5,
            token_usage=TokenUsage(input_tokens=100, output_tokens=30, total_tokens=130),
        )


class _LogCapturePool:
    def __init__(self) -> None:
        self.inserted_logs: list[tuple[Any, ...]] = []

    def connection(self, timeout: float = 10.0) -> Any:
        del timeout
        pool = self

        class _Tx:
            async def __aenter__(self) -> "_Tx":
                return self

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                return None

        class _Cur:
            async def fetchone(self) -> dict[str, Any]:
                return {"id": len(pool.inserted_logs)}

        class _Conn:
            def transaction(self) -> _Tx:
                return _Tx()

            async def execute(self, query: str, params: tuple[Any, ...] = ()) -> _Cur:
                assert "INSERT INTO query_logs" in query
                pool.inserted_logs.append(params)
                return _Cur()

        class _Ctx:
            async def __aenter__(self) -> _Conn:
                return _Conn()

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                return None

        return _Ctx()


def _sample_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="fastapi-112233:0001:aabbccdd",
        document_id=1,
        source_uri="data/sample_docs/fastapi_async_lifecycle.md",
        document_title="FastAPI Async Lifecycle",
        chunk_index=1,
        heading="Lifespan Context Manager",
        content="Store shared database pools on app.state inside the lifespan context manager.",
        vector_rank=1,
        vector_similarity=0.88,
        lexical_rank=1,
        lexical_score=0.55,
        rrf_score=0.03279,
    )


@pytest.mark.asyncio
async def test_threshold_refusal_short_circuits_before_llm() -> None:
    pool: Any = _LogCapturePool()
    retriever: Any = _StubRetriever(
        RetrievalResult(
            chunks=[],
            refusal=RefusalDecision(
                should_refuse=True,
                reason="no_chunks_retrieved",
                max_rrf_score=0.0,
                max_vector_similarity=0.0,
                max_lexical_score=0.0,
            ),
            retrieval_ms=4.2,
        )
    )
    generator = _CountingGenerator(
        GroundedLLMResponse(status="answered", answer="Should never be called", citations=[])
    )
    service = QueryService(pool, retriever, generator, Settings())

    result = await service.execute_query("How do I tune Kafka KRaft?", persist_log=True)
    assert result.status == "insufficient_context"
    assert result.refusal_reason == "no_chunks_retrieved"
    assert generator.calls == 0
    assert result.timings.generation_ms == 0.0
    assert result.query_log_id == 1


@pytest.mark.asyncio
async def test_grounded_query_verifies_citations_and_persists_log() -> None:
    pool: Any = _LogCapturePool()
    chunk = _sample_chunk()
    retriever: Any = _StubRetriever(
        RetrievalResult(
            chunks=[chunk],
            refusal=RefusalDecision(
                should_refuse=False,
                reason=None,
                max_rrf_score=chunk.rrf_score,
                max_vector_similarity=chunk.vector_similarity,
                max_lexical_score=chunk.lexical_score,
            ),
            retrieval_ms=5.1,
        )
    )
    generator = _CountingGenerator(
        GroundedLLMResponse(
            status="answered",
            answer=f"Shared database pools live on app.state [{chunk.chunk_id}].",
            citations=[
                CitationCandidate(
                    chunk_id=chunk.chunk_id,
                    quote=(
                        "Store shared database pools on app.state inside the "
                        "lifespan context manager."
                    ),
                )
            ],
        )
    )
    service = QueryService(pool, retriever, generator, Settings())

    result = await service.execute_query("Where should database pools be stored?", persist_log=True)
    assert result.status == "answered"
    assert result.citation_valid is True
    assert generator.calls == 1
    assert result.token_usage.total_tokens == 130
    assert result.query_log_id == 1


@pytest.mark.asyncio
async def test_retry_async_recovers_and_enforces_timeout() -> None:
    attempts = 0

    async def _flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise RetryableProviderError("transient 429")
        return "ok"

    res = await retry_async(
        _flaky,
        operation_name="test.flaky",
        max_attempts=3,
        timeout_seconds=1.0,
        base_delay_seconds=0.01,
    )
    assert res == "ok"
    assert attempts == 2

    async def _slow() -> str:
        import asyncio

        await asyncio.sleep(0.2)
        return "never"

    with pytest.raises(UpstreamTimeoutError):
        await retry_async(
            _slow,
            operation_name="test.slow",
            max_attempts=2,
            timeout_seconds=0.02,
            base_delay_seconds=0.01,
        )


@pytest.mark.asyncio
async def test_openai_compatible_providers_with_mock_transport() -> None:
    chunk = _sample_chunk()

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"index": 0, "embedding": [0.25] * 64},
                    ]
                },
            )
        if request.url.path.endswith("/chat/completions"):
            payload = {
                "status": "answered",
                "answer": f"Use app.state [{chunk.chunk_id}].",
                "citations": [
                    {
                        "chunk_id": chunk.chunk_id,
                        "quote": (
                            "Store shared database pools on app.state inside the "
                            "lifespan context manager."
                        ),
                    }
                ],
            }
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": json.dumps(payload)}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                },
            )
        return httpx.Response(404)

    settings = Settings(
        llm_provider="openai_compatible",
        embedding_provider="openai_compatible",
        openai_api_key="test-key",
        embedding_dimensions=64,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        embedder = OpenAICompatibleEmbeddingProvider(settings, http_client=client)
        vecs = await embedder.embed_texts(["hello"], task_type="RETRIEVAL_QUERY")
        assert len(vecs) == 1 and len(vecs[0]) == 64

        gen = OpenAICompatibleGenerationProvider(settings, http_client=client)
        out = await gen.generate_grounded_answer(
            query="Where should pools live?",
            chunks=[chunk],
            prompt_version="v1",
        )
        assert out.response.status == "answered"
        assert out.token_usage.total_tokens == 70
