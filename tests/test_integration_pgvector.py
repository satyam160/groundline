"""Live PostgreSQL 16 + pgvector integration tests (opt-in via env var)."""

import hashlib
import math
import os
import re
from pathlib import Path
from typing import Literal

import pytest

from app.core.config import Settings
from app.db.pool import check_database_health, create_and_init_pool
from app.eval.runner import EvalRunner
from app.generation.base import (
    CitationCandidate,
    GroundedLLMResponse,
    RawGenerationResult,
    TokenUsage,
)
from app.generation.query_service import QueryService
from app.ingestion.service import IngestionService, load_directory_documents
from app.retrieval.models import RetrievalConfig, RetrievedChunk
from app.retrieval.service import HybridRetriever

TEST_DB_URL = os.getenv("GROUNDLINE_TEST_DATABASE_URL", "").strip()
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not TEST_DB_URL,
        reason="Set GROUNDLINE_TEST_DATABASE_URL to run live PostgreSQL + pgvector tests.",
    ),
]


class _DeterministicHashEmbedder:
    """Produces repeatable L2-normalized token-hashed vectors for live SQL pgvector tests."""

    model_name = "deterministic-hash-768"
    dimensions = 768
    _STOPWORDS = frozenset(
        {
            "a",
            "an",
            "and",
            "are",
            "at",
            "be",
            "by",
            "do",
            "does",
            "for",
            "from",
            "how",
            "in",
            "is",
            "it",
            "of",
            "on",
            "or",
            "should",
            "that",
            "the",
            "to",
            "use",
            "what",
            "when",
            "which",
            "with",
            "you",
        }
    )

    async def embed_texts(
        self,
        texts: list[str],
        *,
        task_type: Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"],
    ) -> list[list[float]]:
        del task_type
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dimensions
            tokens = [
                tok
                for tok in re.findall(r"[a-z0-9_]+", text.lower())
                if tok not in self._STOPWORDS and len(tok) > 1
            ]
            for tok in tokens:
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                idx = int.from_bytes(digest[:4], "big") % self.dimensions
                sign = 1.0 if (digest[4] % 2 == 0) else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class _ExtractiveStubGenerator:
    """Extracts a verbatim sentence from top chunk for live integration verification."""

    model_name = "extractive-test-stub"

    async def generate_grounded_answer(
        self,
        *,
        query: str,
        chunks: list[RetrievedChunk],
        prompt_version: str,
    ) -> RawGenerationResult:
        del query, prompt_version
        top = chunks[0]
        first_line = next(
            (ln.strip() for ln in top.content.splitlines() if len(ln.strip()) >= 20),
            top.content[:120],
        )
        return RawGenerationResult(
            response=GroundedLLMResponse(
                status="answered",
                answer=f"{first_line} [{top.chunk_id}].",
                citations=[CitationCandidate(chunk_id=top.chunk_id, quote=first_line)],
            ),
            model_name=self.model_name,
            generation_ms=2.0,
            token_usage=TokenUsage(input_tokens=40, output_tokens=15, total_tokens=55),
        )


@pytest.mark.asyncio
async def test_live_postgres_pgvector_end_to_end() -> None:
    settings = Settings(
        env="test",
        database_url=TEST_DB_URL,
        embedding_dimensions=768,
        min_rrf_score=0.012,
        min_vector_similarity=0.22,
        min_lexical_override_score=0.18,
    )
    pool = await create_and_init_pool(settings)
    try:
        connected, has_vec = await check_database_health(pool)
        assert connected and has_vec

        async with pool.connection() as conn:
            await conn.execute(
                "TRUNCATE eval_case_results, eval_runs, query_logs, "
                "document_chunks, documents RESTART IDENTITY CASCADE;"
            )

        embedder = _DeterministicHashEmbedder()
        generator = _ExtractiveStubGenerator()
        ingestion = IngestionService(pool, embedder, settings)
        retriever = HybridRetriever(pool, embedder, settings)
        query_service = QueryService(pool, retriever, generator, settings)
        runner = EvalRunner(pool, query_service, settings, workspace_root=Path.cwd())

        docs = load_directory_documents(Path("data/sample_docs"), workspace_root=Path.cwd())
        first_ingest = await ingestion.ingest_documents(docs)
        assert len(first_ingest) == 4
        assert all(r.status == "ingested" for r in first_ingest)

        second_ingest = await ingestion.ingest_documents(docs)
        assert all(r.status == "skipped" and r.embedded_chunks == 0 for r in second_ingest)

        ok_res = await query_service.execute_query(
            "What is the maximum vector dimension for pgvector HNSW vector and halfvec columns?",
            retrieval_config=RetrievalConfig(
                min_rrf_score=0.012,
                min_vector_similarity=0.22,
                min_lexical_override_score=0.18,
            ),
        )
        assert ok_res.status == "answered"
        assert ok_res.citation_valid is True
        assert ok_res.query_log_id is not None

        refusal_res = await query_service.execute_query(
            "How do you configure Redis Cluster slot hash tags in Kubernetes StatefulSets?",
            retrieval_config=RetrievalConfig(
                min_rrf_score=0.012,
                min_vector_similarity=0.22,
                min_lexical_override_score=0.18,
            ),
        )
        assert refusal_res.status == "insufficient_context"

        run1 = await runner.run_evaluation(run_name="live-v1", prompt_version="v1")
        run2 = await runner.run_evaluation(run_name="live-v2", prompt_version="v2")
        assert run1.metrics.total_cases == 24
        assert run1.metrics.hit_at_k > 0.7
        assert run1.metrics.refusal_accuracy == 1.0

        comp = await runner.compare_runs(baseline_id=run1.id, candidate_id=run2.id)
        assert comp.baseline.id == run1.id
        assert comp.candidate.id == run2.id
    finally:
        await pool.close()
