"""Idempotent PostgreSQL 16 + pgvector schema DDL and dimension checks."""

import logging
from typing import Any

from psycopg import AsyncConnection

from app.core.exceptions import ConfigurationError

logger = logging.getLogger(__name__)


def build_schema_statements(embedding_dimensions: int) -> list[str]:
    """Return ordered DDL statements parameterized by validated vector dimension."""
    if not (64 <= embedding_dimensions <= 2000):
        raise ConfigurationError(
            f"embedding_dimensions={embedding_dimensions} is outside [64, 2000] "
            "supported by pgvector HNSW."
        )

    dims = int(embedding_dimensions)
    return [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        """
        CREATE TABLE IF NOT EXISTS documents (
            id BIGSERIAL PRIMARY KEY,
            source_uri TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            source_type TEXT NOT NULL,
            doc_sha256 CHAR(64) NOT NULL,
            chunk_size INTEGER NOT NULL,
            chunk_overlap INTEGER NOT NULL,
            chunk_count INTEGER NOT NULL DEFAULT 0,
            metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        f"""
        CREATE TABLE IF NOT EXISTS document_chunks (
            chunk_id TEXT PRIMARY KEY,
            document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            chunk_index INTEGER NOT NULL,
            heading TEXT NOT NULL DEFAULT '',
            content TEXT NOT NULL,
            char_count INTEGER NOT NULL,
            chunk_sha256 CHAR(64) NOT NULL,
            embedding vector({dims}) NOT NULL,
            search_tsv tsvector GENERATED ALWAYS AS (
                setweight(to_tsvector('english', coalesce(heading, '')), 'A') ||
                setweight(to_tsvector('english', content), 'B')
            ) STORED,
            metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            UNIQUE (document_id, chunk_index)
        );
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
            ON document_chunks
            USING hnsw (embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_chunks_search_tsv_gin
            ON document_chunks
            USING gin (search_tsv);
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_chunks_sha256
            ON document_chunks (chunk_sha256);
        """,
        """
        CREATE TABLE IF NOT EXISTS query_logs (
            id BIGSERIAL PRIMARY KEY,
            request_id TEXT NOT NULL,
            query_text TEXT NOT NULL,
            status TEXT NOT NULL,
            answer TEXT,
            refusal_reason TEXT,
            citation_valid BOOLEAN,
            citations JSONB NOT NULL DEFAULT '[]'::jsonb,
            retrieved_chunks JSONB NOT NULL DEFAULT '[]'::jsonb,
            verification_details JSONB NOT NULL DEFAULT '{}'::jsonb,
            retrieval_config JSONB NOT NULL DEFAULT '{}'::jsonb,
            max_rrf_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            max_vector_similarity DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            latency_ms DOUBLE PRECISION NOT NULL,
            retrieval_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            generation_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            model_name TEXT,
            prompt_version TEXT NOT NULL DEFAULT 'v1',
            token_usage JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_query_logs_created_at
            ON query_logs (created_at DESC);
        """,
        """
        CREATE TABLE IF NOT EXISTS eval_runs (
            id BIGSERIAL PRIMARY KEY,
            run_name TEXT NOT NULL,
            dataset_path TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            config JSONB NOT NULL,
            total_cases INTEGER NOT NULL,
            answerable_cases INTEGER NOT NULL,
            negative_cases INTEGER NOT NULL,
            hit_at_k DOUBLE PRECISION NOT NULL,
            mrr DOUBLE PRECISION NOT NULL,
            refusal_accuracy DOUBLE PRECISION NOT NULL,
            citation_validity DOUBLE PRECISION NOT NULL,
            overall_pass_rate DOUBLE PRECISION NOT NULL,
            p50_latency_ms DOUBLE PRECISION NOT NULL,
            p95_latency_ms DOUBLE PRECISION NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        );
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_eval_runs_created_at
            ON eval_runs (created_at DESC);
        """,
        """
        CREATE TABLE IF NOT EXISTS eval_case_results (
            id BIGSERIAL PRIMARY KEY,
            eval_run_id BIGINT NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
            case_id TEXT NOT NULL,
            category TEXT NOT NULL,
            query_text TEXT NOT NULL,
            should_refuse BOOLEAN NOT NULL,
            expected_sources JSONB NOT NULL DEFAULT '[]'::jsonb,
            actual_status TEXT NOT NULL,
            hit BOOLEAN NOT NULL,
            reciprocal_rank DOUBLE PRECISION NOT NULL,
            refusal_correct BOOLEAN NOT NULL,
            citation_valid BOOLEAN,
            passed BOOLEAN NOT NULL,
            answer TEXT,
            failure_reason TEXT,
            max_rrf_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
            latency_ms DOUBLE PRECISION NOT NULL,
            retrieved_chunks JSONB NOT NULL DEFAULT '[]'::jsonb,
            citations JSONB NOT NULL DEFAULT '[]'::jsonb
        );
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_eval_case_results_run_id
            ON eval_case_results (eval_run_id);
        """,
    ]


async def ensure_schema(
    conn: AsyncConnection[dict[str, Any]], embedding_dimensions: int
) -> None:
    """Create extensions, tables, and indexes idempotently, verifying vector dims."""
    async with conn.transaction():
        for stmt in build_schema_statements(embedding_dimensions):
            await conn.execute(stmt)

        # Fail fast if an existing database was initialized with a different vector dimension.
        cur = await conn.execute(
            """
            SELECT format_type(a.atttypid, a.atttypmod) AS column_type
            FROM pg_attribute a
            JOIN pg_class c ON a.attrelid = c.oid
            WHERE c.relname = 'document_chunks'
              AND a.attname = 'embedding'
              AND a.attnum > 0
              AND NOT a.attisdropped;
            """
        )
        row = await cur.fetchone()
        if row is not None:
            col_type = str(row["column_type"])
            expected = f"vector({embedding_dimensions})"
            if col_type != expected:
                raise ConfigurationError(
                    f"Existing document_chunks.embedding column has type {col_type}, "
                    f"expected {expected}. Update GROUNDLINE_EMBEDDING_DIMENSIONS "
                    "or recreate schema."
                )

    logger.info("Database schema verified", extra={"embedding_dimensions": embedding_dimensions})
