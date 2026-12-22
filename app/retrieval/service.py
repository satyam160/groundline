"""Hybrid SQL retrieval executing pgvector HNSW + tsvector GIN RRF fusion."""

import logging
import time

from pgvector import Vector

from app.core.config import Settings
from app.core.exceptions import ValidationDomainError
from app.db.pool import AsyncDictPool, acquire_connection
from app.generation.base import EmbeddingProvider
from app.retrieval.models import RetrievalConfig, RetrievalResult, RetrievedChunk
from app.retrieval.rrf import evaluate_refusal_threshold

logger = logging.getLogger(__name__)

# Keep vector_raw isolated in its own ORDER BY ... LIMIT subquery so PostgreSQL's
# planner uses the HNSW index scan before computing dense ROW_NUMBER() ranks.
HYBRID_RRF_SQL = """
WITH vector_raw AS (
    SELECT
        c.chunk_id,
        c.document_id,
        c.chunk_index,
        c.heading,
        c.content,
        (1.0 - (c.embedding <=> %(query_embedding)s))::double precision AS vector_similarity
    FROM document_chunks c
    ORDER BY c.embedding <=> %(query_embedding)s ASC
    LIMIT %(candidate_k)s
),
vector_candidates AS (
    SELECT
        chunk_id,
        document_id,
        chunk_index,
        heading,
        content,
        vector_similarity,
        ROW_NUMBER() OVER (ORDER BY vector_similarity DESC, chunk_id ASC)::integer AS vector_rank
    FROM vector_raw
),
lexical_query AS (
    SELECT
        nullif(
            CASE
                WHEN position('!' IN raw_q) > 0 THEN raw_q
                ELSE replace(raw_q, ' & ', ' | ')
            END,
            ''
        )::tsquery AS ts_q
    FROM (
        SELECT websearch_to_tsquery('english', %(query_text)s)::text AS raw_q
    ) q
),
lexical_raw AS (
    SELECT
        c.chunk_id,
        c.document_id,
        c.chunk_index,
        c.heading,
        c.content,
        ts_rank_cd(c.search_tsv, lq.ts_q, 32)::double precision AS lexical_score
    FROM document_chunks c
    CROSS JOIN lexical_query lq
    WHERE lq.ts_q IS NOT NULL AND c.search_tsv @@ lq.ts_q
    ORDER BY lexical_score DESC, c.chunk_id ASC
    LIMIT %(candidate_k)s
),
lexical_candidates AS (
    SELECT
        chunk_id,
        document_id,
        chunk_index,
        heading,
        content,
        lexical_score,
        ROW_NUMBER() OVER (ORDER BY lexical_score DESC, chunk_id ASC)::integer AS lexical_rank
    FROM lexical_raw
),
fused AS (
    SELECT
        COALESCE(v.chunk_id, l.chunk_id) AS chunk_id,
        COALESCE(v.document_id, l.document_id) AS document_id,
        COALESCE(v.chunk_index, l.chunk_index) AS chunk_index,
        COALESCE(v.heading, l.heading) AS heading,
        COALESCE(v.content, l.content) AS content,
        v.vector_rank,
        COALESCE(v.vector_similarity, 0.0)::double precision AS vector_similarity,
        l.lexical_rank,
        COALESCE(l.lexical_score, 0.0)::double precision AS lexical_score,
        (
            COALESCE(
                %(vector_weight)s::double precision / (%(rrf_k)s + v.vector_rank),
                0.0
            )
            + COALESCE(
                %(lexical_weight)s::double precision / (%(rrf_k)s + l.lexical_rank),
                0.0
            )
        )::double precision AS rrf_score
    FROM vector_candidates v
    FULL OUTER JOIN lexical_candidates l ON v.chunk_id = l.chunk_id
)
SELECT
    f.chunk_id,
    f.document_id,
    d.source_uri,
    d.title AS document_title,
    f.chunk_index,
    f.heading,
    f.content,
    f.vector_rank,
    f.vector_similarity,
    f.lexical_rank,
    f.lexical_score,
    f.rrf_score
FROM fused f
JOIN documents d ON d.id = f.document_id
ORDER BY f.rrf_score DESC, f.vector_similarity DESC, f.lexical_score DESC, f.chunk_id ASC
LIMIT %(top_k)s;
"""


class HybridRetriever:
    """Queries PostgreSQL using HNSW vector search + GIN tsvector RRF fusion."""

    def __init__(
        self,
        pool: AsyncDictPool,
        embedding_provider: EmbeddingProvider,
        settings: Settings,
    ) -> None:
        self._pool = pool
        self._embedder = embedding_provider
        self._settings = settings

    async def retrieve(
        self,
        query: str,
        *,
        config: RetrievalConfig | None = None,
    ) -> RetrievalResult:
        """Embed the query, execute hybrid SQL RRF, and evaluate refusal threshold."""
        cleaned = query.strip()
        if not cleaned:
            raise ValidationDomainError("Query text must not be empty.")

        cfg = config or RetrievalConfig(
            top_k=self._settings.top_k,
            candidate_k=self._settings.candidate_k,
            rrf_k=self._settings.rrf_k,
            vector_weight=self._settings.vector_weight,
            lexical_weight=self._settings.lexical_weight,
            min_rrf_score=self._settings.min_rrf_score,
            min_vector_similarity=self._settings.min_vector_similarity,
            min_lexical_override_score=self._settings.min_lexical_override_score,
        )

        started = time.perf_counter()
        vectors = await self._embedder.embed_texts([cleaned], task_type="RETRIEVAL_QUERY")
        query_vec = Vector(vectors[0])

        candidate_k = max(cfg.candidate_k, cfg.top_k * 3)
        timeout_ms = int(self._settings.db_statement_timeout_ms)
        ef_search = int(self._settings.hnsw_ef_search)

        async with acquire_connection(self._pool) as conn, conn.transaction():
            await conn.execute(f"SET LOCAL statement_timeout = '{timeout_ms}ms';")
            await conn.execute(f"SET LOCAL hnsw.ef_search = {ef_search};")
            cur = await conn.execute(
                HYBRID_RRF_SQL,
                {
                    "query_embedding": query_vec,
                    "query_text": cleaned,
                    "candidate_k": candidate_k,
                    "rrf_k": cfg.rrf_k,
                    "vector_weight": cfg.vector_weight,
                    "lexical_weight": cfg.lexical_weight,
                    "top_k": cfg.top_k,
                },
            )
            rows = await cur.fetchall()

        chunks = [
            RetrievedChunk(
                chunk_id=str(row["chunk_id"]),
                document_id=int(row["document_id"]),
                source_uri=str(row["source_uri"]),
                document_title=str(row["document_title"]),
                chunk_index=int(row["chunk_index"]),
                heading=str(row["heading"]),
                content=str(row["content"]),
                vector_rank=int(row["vector_rank"]) if row["vector_rank"] is not None else None,
                vector_similarity=float(row["vector_similarity"]),
                lexical_rank=int(row["lexical_rank"]) if row["lexical_rank"] is not None else None,
                lexical_score=float(row["lexical_score"]),
                rrf_score=float(row["rrf_score"]),
            )
            for row in rows
        ]
        refusal = evaluate_refusal_threshold(chunks, cfg)
        elapsed_ms = (time.perf_counter() - started) * 1000.0

        logger.info(
            "Hybrid retrieval completed",
            extra={
                "chunk_count": len(chunks),
                "should_refuse": refusal.should_refuse,
                "max_rrf_score": round(refusal.max_rrf_score, 6),
                "max_vector_similarity": round(refusal.max_vector_similarity, 4),
                "retrieval_ms": round(elapsed_ms, 2),
            },
        )
        return RetrievalResult(chunks=chunks, refusal=refusal, retrieval_ms=elapsed_ms)
