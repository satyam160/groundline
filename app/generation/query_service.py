"""End-to-end grounded RAG query pipeline with telemetry persistence."""

import json
import logging
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.core.config import Settings
from app.core.logging import request_id_var
from app.db.pool import AsyncDictPool, acquire_connection
from app.generation.base import GenerationProvider, TokenUsage
from app.generation.prompts import get_prompt_template
from app.generation.verifier import VerificationResult, VerifiedCitation, verify_citations
from app.retrieval.models import RetrievalConfig, RetrievedChunk
from app.retrieval.service import HybridRetriever

logger = logging.getLogger(__name__)

QueryStatus = Literal["answered", "insufficient_context", "verification_failed"]


class QueryTimings(BaseModel):
    """Breakdown of end-to-end request latency."""

    retrieval_ms: float
    generation_ms: float
    total_ms: float


class QueryResult(BaseModel):
    """Structured API and evaluation response for a single query execution."""

    query_log_id: int | None = None
    request_id: str
    query: str
    status: QueryStatus
    answer: str
    refusal_reason: str | None = None
    citation_valid: bool
    citations: list[VerifiedCitation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    verification: VerificationResult
    retrieval_config: RetrievalConfig
    max_rrf_score: float
    max_vector_similarity: float
    timings: QueryTimings
    model_name: str | None = None
    prompt_version: str
    token_usage: TokenUsage = Field(default_factory=TokenUsage)


class QueryLogSummary(BaseModel):
    """Historical query execution record from query_logs."""

    id: int
    request_id: str
    query_text: str
    status: QueryStatus
    answer: str | None
    refusal_reason: str | None
    citation_valid: bool | None
    max_rrf_score: float
    max_vector_similarity: float
    latency_ms: float
    model_name: str | None
    prompt_version: str
    created_at: str
    citations: list[VerifiedCitation] = Field(default_factory=list)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    verification_details: dict[str, Any] = Field(default_factory=dict)


class QueryService:
    """Orchestrates retrieval, thresholded refusal, LLM generation, verification, and logging."""

    def __init__(
        self,
        pool: AsyncDictPool,
        retriever: HybridRetriever,
        generator: GenerationProvider,
        settings: Settings,
    ) -> None:
        self._pool = pool
        self._retriever = retriever
        self._generator = generator
        self._settings = settings

    async def execute_query(
        self,
        query: str,
        *,
        retrieval_config: RetrievalConfig | None = None,
        prompt_version: str | None = None,
        strict_citations: bool | None = None,
        persist_log: bool = True,
    ) -> QueryResult:
        """Run full grounded RAG pipeline and optionally persist telemetry to query_logs."""
        p_version = prompt_version or self._settings.prompt_version
        get_prompt_template(p_version)

        strict = self._settings.strict_citations if strict_citations is None else strict_citations
        cfg = retrieval_config or RetrievalConfig(
            top_k=self._settings.top_k,
            candidate_k=self._settings.candidate_k,
            rrf_k=self._settings.rrf_k,
            vector_weight=self._settings.vector_weight,
            lexical_weight=self._settings.lexical_weight,
            min_rrf_score=self._settings.min_rrf_score,
            min_vector_similarity=self._settings.min_vector_similarity,
            min_lexical_override_score=self._settings.min_lexical_override_score,
        )

        total_started = time.perf_counter()
        retrieval = await self._retriever.retrieve(query, config=cfg)

        req_id = request_id_var.get()
        if retrieval.refusal.should_refuse:
            total_ms = (time.perf_counter() - total_started) * 1000.0
            verification = VerificationResult(
                final_status="insufficient_context",
                citation_valid=True,
            )
            result = QueryResult(
                request_id=req_id,
                query=query,
                status="insufficient_context",
                answer=(
                    "Insufficient grounded context in indexed documentation to answer this query "
                    f"({retrieval.refusal.reason})."
                ),
                refusal_reason=retrieval.refusal.reason,
                citation_valid=True,
                citations=[],
                retrieved_chunks=retrieval.chunks,
                verification=verification,
                retrieval_config=cfg,
                max_rrf_score=retrieval.refusal.max_rrf_score,
                max_vector_similarity=retrieval.refusal.max_vector_similarity,
                timings=QueryTimings(
                    retrieval_ms=retrieval.retrieval_ms,
                    generation_ms=0.0,
                    total_ms=total_ms,
                ),
                model_name=None,
                prompt_version=p_version,
                token_usage=TokenUsage(),
            )
            if persist_log:
                result.query_log_id = await self._persist_query_log(result)
            return result

        generation = await self._generator.generate_grounded_answer(
            query=query,
            chunks=retrieval.chunks,
            prompt_version=p_version,
        )
        verification = verify_citations(
            generation.response,
            retrieval.chunks,
            strict=strict,
        )
        total_ms = (time.perf_counter() - total_started) * 1000.0

        refusal_reason: str | None = None
        answer_text = generation.response.answer
        if verification.final_status == "insufficient_context":
            refusal_reason = "model_insufficient_context"
        elif verification.final_status == "verification_failed":
            refusal_reason = "; ".join(verification.failure_reasons)

        result = QueryResult(
            request_id=req_id,
            query=query,
            status=verification.final_status,
            answer=answer_text,
            refusal_reason=refusal_reason,
            citation_valid=verification.citation_valid,
            citations=verification.citations,
            retrieved_chunks=retrieval.chunks,
            verification=verification,
            retrieval_config=cfg,
            max_rrf_score=retrieval.refusal.max_rrf_score,
            max_vector_similarity=retrieval.refusal.max_vector_similarity,
            timings=QueryTimings(
                retrieval_ms=retrieval.retrieval_ms,
                generation_ms=generation.generation_ms,
                total_ms=total_ms,
            ),
            model_name=generation.model_name,
            prompt_version=p_version,
            token_usage=generation.token_usage,
        )
        if persist_log:
            result.query_log_id = await self._persist_query_log(result)
        return result

    async def list_query_logs(self, limit: int = 50) -> list[QueryLogSummary]:
        """Return recent query executions from query_logs."""
        bounded_limit = max(1, min(limit, 200))
        async with acquire_connection(self._pool) as conn:
            cur = await conn.execute(
                """
                SELECT id, request_id, query_text, status, answer, refusal_reason,
                       citation_valid, citations, retrieved_chunks, verification_details,
                       max_rrf_score, max_vector_similarity, latency_ms,
                       model_name, prompt_version, created_at
                FROM query_logs
                ORDER BY created_at DESC, id DESC
                LIMIT %s;
                """,
                (bounded_limit,),
            )
            rows = await cur.fetchall()

        return [
            QueryLogSummary(
                id=int(row["id"]),
                request_id=str(row["request_id"]),
                query_text=str(row["query_text"]),
                status=row["status"],
                answer=row["answer"],
                refusal_reason=row["refusal_reason"],
                citation_valid=row["citation_valid"],
                max_rrf_score=float(row["max_rrf_score"]),
                max_vector_similarity=float(row["max_vector_similarity"]),
                latency_ms=float(row["latency_ms"]),
                model_name=row["model_name"],
                prompt_version=str(row["prompt_version"]),
                created_at=row["created_at"].isoformat(),
                citations=[VerifiedCitation.model_validate(c) for c in (row["citations"] or [])],
                retrieved_chunks=[
                    RetrievedChunk.model_validate(c) for c in (row["retrieved_chunks"] or [])
                ],
                verification_details=dict(row["verification_details"] or {}),
            )
            for row in rows
        ]

    async def _persist_query_log(self, result: QueryResult) -> int:
        citations_json = json.dumps([c.model_dump() for c in result.citations])
        chunks_json = json.dumps([c.model_dump() for c in result.retrieved_chunks])
        verification_json = json.dumps(result.verification.model_dump())
        config_json = json.dumps(result.retrieval_config.model_dump())
        usage_json = json.dumps(result.token_usage.model_dump())

        async with acquire_connection(self._pool) as conn, conn.transaction():
            cur = await conn.execute(
                """
                INSERT INTO query_logs (
                    request_id, query_text, status, answer, refusal_reason,
                    citation_valid, citations, retrieved_chunks, verification_details,
                    retrieval_config, max_rrf_score, max_vector_similarity,
                    latency_ms, retrieval_ms, generation_ms,
                    model_name, prompt_version, token_usage
                )
                VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s::jsonb, %s::jsonb, %s::jsonb,
                    %s::jsonb, %s, %s,
                    %s, %s, %s,
                    %s, %s, %s::jsonb
                )
                RETURNING id;
                """,
                (
                    result.request_id,
                    result.query,
                    result.status,
                    result.answer,
                    result.refusal_reason,
                    result.citation_valid,
                    citations_json,
                    chunks_json,
                    verification_json,
                    config_json,
                    result.max_rrf_score,
                    result.max_vector_similarity,
                    result.timings.total_ms,
                    result.timings.retrieval_ms,
                    result.timings.generation_ms,
                    result.model_name,
                    result.prompt_version,
                    usage_json,
                ),
            )
            row = await cur.fetchone()
            assert row is not None
            return int(row["id"])
