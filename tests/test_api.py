"""FastAPI endpoint tests with dependency-injected mock DB/LLM boundaries."""

from pathlib import Path
from typing import Any

import httpx
import pytest

from app.api import deps
from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.eval.metrics import EvalAggregateMetrics, EvalCaseOutcome
from app.eval.runner import EvalCaseDiff, EvalRunComparison, EvalRunDetail, EvalRunSummary
from app.generation.query_service import QueryLogSummary, QueryResult, QueryTimings
from app.generation.verifier import VerificationResult, VerifiedCitation
from app.ingestion.service import DocumentSummary, IngestDocumentResult
from app.main import create_app
from app.retrieval.models import RetrievalConfig, RetrievedChunk


class _FakePool:
    def connection(self, timeout: float = 10.0) -> Any:
        del timeout

        class _Cur:
            async def fetchone(self) -> dict[str, Any]:
                return {"has_vector": True}

        class _Conn:
            async def execute(self, _sql: str) -> _Cur:
                return _Cur()

        class _Ctx:
            async def __aenter__(self) -> _Conn:
                return _Conn()

            async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
                return None

        return _Ctx()


class _FakeIngestionService:
    def __init__(self) -> None:
        self.docs: list[DocumentSummary] = []

    async def ingest_documents(
        self,
        documents: list[Any],
        *,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> list[IngestDocumentResult]:
        del chunk_size, chunk_overlap
        results: list[IngestDocumentResult] = []
        for idx, doc in enumerate(documents, start=1):
            self.docs.append(
                DocumentSummary(
                    id=idx,
                    source_uri=doc.source_uri,
                    title=doc.title,
                    source_type=doc.source_type,
                    doc_sha256="a" * 64,
                    chunk_size=900,
                    chunk_overlap=150,
                    chunk_count=2,
                    updated_at="2026-12-21T00:00:00+00:00",
                )
            )
            results.append(
                IngestDocumentResult(
                    document_id=idx,
                    source_uri=doc.source_uri,
                    title=doc.title,
                    status="ingested",
                    doc_sha256="a" * 64,
                    total_chunks=2,
                    embedded_chunks=2,
                    reused_chunks=0,
                )
            )
        return results

    async def list_documents(self) -> list[DocumentSummary]:
        return self.docs


class _FakeQueryService:
    async def execute_query(
        self,
        query: str,
        *,
        retrieval_config: RetrievalConfig | None = None,
        prompt_version: str | None = None,
        strict_citations: bool | None = None,
        persist_log: bool = True,
    ) -> QueryResult:
        del strict_citations, persist_log
        cfg = retrieval_config or RetrievalConfig()
        p_ver = prompt_version or "v1"
        if "kafka" in query.lower():
            return QueryResult(
                query_log_id=2,
                request_id="req-api",
                query=query,
                status="insufficient_context",
                answer="Insufficient grounded context.",
                refusal_reason="max_rrf_score (0.00000) below min_rrf_score (0.01200)",
                citation_valid=True,
                citations=[],
                retrieved_chunks=[],
                verification=VerificationResult(
                    final_status="insufficient_context",
                    citation_valid=True,
                ),
                retrieval_config=cfg,
                max_rrf_score=0.0,
                max_vector_similarity=0.0,
                timings=QueryTimings(retrieval_ms=3.0, generation_ms=0.0, total_ms=3.5),
                prompt_version=p_ver,
            )

        chunk = RetrievedChunk(
            chunk_id="pgvec-123456:0000:deadbeef",
            document_id=1,
            source_uri="data/sample_docs/postgresql_pgvector_hybrid_search.md",
            document_title="pgvector Guide",
            chunk_index=0,
            heading="Vector Storage",
            content="Standard vector columns support up to 2,000 dimensions.",
            vector_rank=1,
            vector_similarity=0.91,
            lexical_rank=1,
            lexical_score=0.61,
            rrf_score=0.03279,
        )
        return QueryResult(
            query_log_id=1,
            request_id="req-api",
            query=query,
            status="answered",
            answer="Vector columns support up to 2,000 dimensions [pgvec-123456:0000:deadbeef].",
            citation_valid=True,
            citations=[
                VerifiedCitation(
                    chunk_id=chunk.chunk_id,
                    quote="Standard vector columns support up to 2,000 dimensions.",
                    verified=True,
                    source_uri=chunk.source_uri,
                    heading=chunk.heading,
                )
            ],
            retrieved_chunks=[chunk],
            verification=VerificationResult(final_status="answered", citation_valid=True),
            retrieval_config=cfg,
            max_rrf_score=chunk.rrf_score,
            max_vector_similarity=chunk.vector_similarity,
            timings=QueryTimings(retrieval_ms=4.0, generation_ms=15.0, total_ms=20.0),
            model_name="gemini-4-hydrogen",
            prompt_version=p_ver,
        )

    async def list_query_logs(self, limit: int = 30) -> list[QueryLogSummary]:
        del limit
        return [
            QueryLogSummary(
                id=1,
                request_id="req-api",
                query_text="Max pgvector dimensions?",
                status="answered",
                answer="Up to 2,000.",
                refusal_reason=None,
                citation_valid=True,
                max_rrf_score=0.03279,
                max_vector_similarity=0.91,
                latency_ms=20.0,
                model_name="gemini-4-hydrogen",
                prompt_version="v1",
                created_at="2026-12-21T00:00:00+00:00",
            )
        ]


class _FakeEvalRunner:
    def _summary(self, run_id: int, run_name: str, prompt_version: str) -> EvalRunSummary:
        return EvalRunSummary(
            id=run_id,
            run_name=run_name,
            dataset_path="eval/golden_set.jsonl",
            prompt_version=prompt_version,
            config={"top_k": 5, "prompt_version": prompt_version},
            metrics=EvalAggregateMetrics(
                total_cases=24,
                answerable_cases=18,
                negative_cases=6,
                hit_at_k=0.9444,
                mrr=0.8889,
                refusal_accuracy=1.0,
                citation_validity=0.9444,
                overall_pass_rate=0.9583,
                p50_latency_ms=120.0,
                p95_latency_ms=240.0,
            ),
            created_at="2026-12-21T00:00:00+00:00",
        )

    async def run_evaluation(self, **kwargs: Any) -> EvalRunDetail:
        summary = self._summary(1, kwargs["run_name"], kwargs.get("prompt_version") or "v1")
        return EvalRunDetail(
            **summary.model_dump(),
            cases=[
                EvalCaseOutcome(
                    case_id="Q01",
                    category="vector_indexing",
                    query_text="Max vector dim?",
                    should_refuse=False,
                    expected_sources=["postgresql_pgvector_hybrid_search.md"],
                    actual_status="answered",
                    hit=True,
                    reciprocal_rank=1.0,
                    refusal_correct=True,
                    citation_valid=True,
                    passed=True,
                    max_rrf_score=0.03279,
                    latency_ms=110.0,
                )
            ],
        )

    async def list_runs(self, limit: int = 50) -> list[EvalRunSummary]:
        del limit
        return [self._summary(2, "cand", "v2"), self._summary(1, "base", "v1")]

    async def get_run_detail(self, run_id: int) -> EvalRunDetail:
        if run_id == 999:
            raise NotFoundError("Evaluation run 999 not found.")
        return EvalRunDetail(**self._summary(run_id, "base", "v1").model_dump(), cases=[])

    async def compare_runs(self, *, baseline_id: int, candidate_id: int) -> EvalRunComparison:
        return EvalRunComparison(
            baseline=self._summary(baseline_id, "base", "v1"),
            candidate=self._summary(candidate_id, "cand", "v2"),
            deltas={"hit_at_k": 0.0, "mrr": 0.05},
            case_diffs=[
                EvalCaseDiff(
                    case_id="Q01",
                    category="vector_indexing",
                    query_text="Max vector dim?",
                    should_refuse=False,
                    baseline_passed=False,
                    candidate_passed=True,
                    baseline_status="verification_failed",
                    candidate_status="answered",
                    transition="improved",
                )
            ],
        )


def _build_test_app() -> Any:
    app = create_app(Settings(env="test"), skip_lifespan=True)
    ingest = _FakeIngestionService()
    query = _FakeQueryService()
    eval_runner = _FakeEvalRunner()
    pool = _FakePool()
    app.dependency_overrides[deps.get_db_pool_dep] = lambda: pool
    app.dependency_overrides[deps.get_ingestion_service_dep] = lambda: ingest
    app.dependency_overrides[deps.get_query_service_dep] = lambda: query
    app.dependency_overrides[deps.get_eval_runner_dep] = lambda: eval_runner
    return app


@pytest.mark.asyncio
async def test_api_endpoints_and_problem_details() -> None:
    app = _build_test_app()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        h = await client.get("/health", headers={"X-Request-ID": "trace-abc-123"})
        assert h.status_code == 200
        assert h.headers["X-Request-ID"] == "trace-abc-123"
        assert h.json()["pgvector"] is True

        ing = await client.post(
            "/api/v1/ingest",
            json={
                "documents": [
                    {
                        "source_uri": "docs/inline.md",
                        "title": "Inline",
                        "content": "# Heading\n\nBody text.",
                    }
                ]
            },
        )
        assert ing.status_code == 200
        assert ing.json()["ingested_count"] == 1

        up = await client.post(
            "/api/v1/ingest/upload",
            files={"file": ("note.md", b"# Uploaded\n\nContent", "text/markdown")},
        )
        assert up.status_code == 200
        assert up.json()["ingested_count"] == 1

        docs = await client.get("/api/v1/documents")
        assert docs.status_code == 200
        assert len(docs.json()) == 2

        bad_ing = await client.post("/api/v1/ingest", json={})
        assert bad_ing.status_code == 422
        assert bad_ing.headers["content-type"].startswith("application/problem+json")
        assert bad_ing.json()["status"] == 422

        q_ok = await client.post("/api/v1/query", json={"query": "What is max vector dim?"})
        assert q_ok.status_code == 200
        assert q_ok.json()["status"] == "answered"
        assert q_ok.json()["citation_valid"] is True

        q_ref = await client.post("/api/v1/query", json={"query": "How to configure Kafka KRaft?"})
        assert q_ref.status_code == 200
        assert q_ref.json()["status"] == "insufficient_context"

        logs = await client.get("/api/v1/query-logs")
        assert logs.status_code == 200
        assert len(logs.json()) == 1

        ev_run = await client.post("/api/v1/evals/run", json={"run_name": "smoke"})
        assert ev_run.status_code == 200
        assert ev_run.json()["metrics"]["hit_at_k"] == pytest.approx(0.9444)

        ev_list = await client.get("/api/v1/evals/runs")
        assert ev_list.status_code == 200 and len(ev_list.json()) == 2

        ev_404 = await client.get("/api/v1/evals/runs/999")
        assert ev_404.status_code == 404
        assert ev_404.headers["content-type"].startswith("application/problem+json")

        ev_cmp = await client.get("/api/v1/evals/compare?baseline_id=1&candidate_id=2")
        assert ev_cmp.status_code == 200
        assert ev_cmp.json()["case_diffs"][0]["transition"] == "improved"


@pytest.mark.asyncio
async def test_single_container_spa_serving_preserves_api_404(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text(
        "<html><body>groundline-ui</body></html>", encoding="utf-8"
    )
    (assets_dir / "bundle.js").write_text("console.log('ok');", encoding="utf-8")

    app = create_app(
        Settings(env="test", serve_frontend=True, frontend_dist_dir=str(dist_dir)),
        skip_lifespan=True,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        root_res = await client.get("/")
        assert root_res.status_code == 200
        assert "groundline-ui" in root_res.text

        asset_res = await client.get("/assets/bundle.js")
        assert asset_res.status_code == 200
        assert "console.log('ok');" in asset_res.text

        missing_api = await client.get("/api/v1/unknown-endpoint")
        assert missing_api.status_code == 404
        assert missing_api.headers["content-type"].startswith("application/problem+json")
