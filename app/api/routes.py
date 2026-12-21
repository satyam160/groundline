"""FastAPI route definitions for ingestion, grounded querying, and evaluation."""

from pathlib import Path

from fastapi import APIRouter, File, Form, Query, UploadFile

from app.api.deps import (
    DbPoolDep,
    EvalRunnerDep,
    IngestionServiceDep,
    QueryServiceDep,
    SettingsDep,
)
from app.api.schemas import (
    DocumentSummarySchema,
    EvalRunRequest,
    HealthResponse,
    IngestDocumentResultSchema,
    IngestRequest,
    IngestResponse,
    QueryRequest,
)
from app.core.exceptions import ValidationDomainError
from app.db.pool import check_database_health
from app.eval.runner import EvalRunComparison, EvalRunDetail, EvalRunSummary
from app.generation.query_service import QueryLogSummary, QueryResult
from app.ingestion.service import (
    DocumentInput,
    IngestDocumentResult,
    load_directory_documents,
    load_file_bytes,
)

router = APIRouter()


def _summarize_ingest(results: list[IngestDocumentResult]) -> IngestResponse:
    items = [
        IngestDocumentResultSchema(
            document_id=r.document_id,
            source_uri=r.source_uri,
            title=r.title,
            status=r.status,
            doc_sha256=r.doc_sha256,
            total_chunks=r.total_chunks,
            embedded_chunks=r.embedded_chunks,
            reused_chunks=r.reused_chunks,
        )
        for r in results
    ]
    return IngestResponse(
        total_documents=len(items),
        ingested_count=sum(1 for i in items if i.status == "ingested"),
        updated_count=sum(1 for i in items if i.status == "updated"),
        skipped_count=sum(1 for i in items if i.status == "skipped"),
        embedded_chunks=sum(i.embedded_chunks for i in items),
        reused_chunks=sum(i.reused_chunks for i in items),
        results=items,
    )


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health(pool: DbPoolDep, settings: SettingsDep) -> HealthResponse:
    """Verify PostgreSQL connectivity and pgvector availability."""
    _, has_vector = await check_database_health(pool)
    return HealthResponse(
        status="ok",
        database="connected",
        pgvector=has_vector,
        llm_provider=settings.llm_provider,
        embedding_provider=settings.embedding_provider,
        embedding_dimensions=settings.embedding_dimensions,
    )


@router.post("/api/v1/ingest", response_model=IngestResponse, tags=["ingestion"])
async def ingest_documents(
    payload: IngestRequest,
    service: IngestionServiceDep,
) -> IngestResponse:
    """Ingest inline Markdown/text documents or a workspace directory idempotently."""
    docs: list[DocumentInput] = []
    if payload.directory_path is not None:
        docs = load_directory_documents(
            Path(payload.directory_path),
            workspace_root=Path.cwd(),
        )
    elif payload.documents is not None:
        for item in payload.documents:
            docs.append(
                load_file_bytes(
                    source_uri=item.source_uri,
                    data=item.content.encode("utf-8"),
                    title=item.title,
                    source_type=item.source_type,
                    metadata=item.metadata,
                )
            )

    results = await service.ingest_documents(
        docs,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
    )
    return _summarize_ingest(results)


@router.post("/api/v1/ingest/upload", response_model=IngestResponse, tags=["ingestion"])
async def upload_document(
    service: IngestionServiceDep,
    file: UploadFile = File(...),
    source_uri: str | None = Form(default=None),
    title: str | None = Form(default=None),
    chunk_size: int | None = Form(default=None),
    chunk_overlap: int | None = Form(default=None),
) -> IngestResponse:
    """Ingest an uploaded .md, .txt, or .pdf file idempotently."""
    filename = file.filename or "uploaded.txt"
    raw_bytes = await file.read()
    if not raw_bytes:
        raise ValidationDomainError("Uploaded file is empty.")

    doc = load_file_bytes(
        source_uri=source_uri or f"uploads/{filename}",
        data=raw_bytes,
        title=title,
    )
    results = await service.ingest_documents(
        [doc],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return _summarize_ingest(results)


@router.get("/api/v1/documents", response_model=list[DocumentSummarySchema], tags=["ingestion"])
async def list_documents(service: IngestionServiceDep) -> list[DocumentSummarySchema]:
    """List ingested documents with SHA-256 hashes and chunk counts."""
    docs = await service.list_documents()
    return [
        DocumentSummarySchema(
            id=d.id,
            source_uri=d.source_uri,
            title=d.title,
            source_type=d.source_type,
            doc_sha256=d.doc_sha256,
            chunk_size=d.chunk_size,
            chunk_overlap=d.chunk_overlap,
            chunk_count=d.chunk_count,
            updated_at=d.updated_at,
        )
        for d in docs
    ]


@router.post("/api/v1/query", response_model=QueryResult, tags=["query"])
async def query_docs(
    payload: QueryRequest,
    service: QueryServiceDep,
    settings: SettingsDep,
) -> QueryResult:
    """Run hybrid retrieval, thresholded refusal check, grounded generation, and verification."""
    cfg = payload.to_retrieval_config(settings)
    return await service.execute_query(
        payload.query,
        retrieval_config=cfg,
        prompt_version=payload.prompt_version,
        strict_citations=payload.strict_citations,
        persist_log=True,
    )


@router.get("/api/v1/query-logs", response_model=list[QueryLogSummary], tags=["query"])
async def list_query_logs(
    service: QueryServiceDep,
    limit: int = Query(default=30, ge=1, le=200),
) -> list[QueryLogSummary]:
    """Fetch recent persisted queries with rank breakdowns and citation audits."""
    return await service.list_query_logs(limit=limit)


@router.post("/api/v1/evals/run", response_model=EvalRunDetail, tags=["evaluations"])
async def run_evaluation(
    payload: EvalRunRequest,
    runner: EvalRunnerDep,
    settings: SettingsDep,
) -> EvalRunDetail:
    """Execute the golden evaluation dataset and persist versioned metrics."""
    cfg = payload.to_retrieval_config(settings)
    return await runner.run_evaluation(
        run_name=payload.run_name,
        dataset_path=payload.dataset_path,
        retrieval_config=cfg,
        prompt_version=payload.prompt_version,
        strict_citations=payload.strict_citations,
    )


@router.get("/api/v1/evals/runs", response_model=list[EvalRunSummary], tags=["evaluations"])
async def list_eval_runs(
    runner: EvalRunnerDep,
    limit: int = Query(default=50, ge=1, le=200),
) -> list[EvalRunSummary]:
    """List historical evaluation runs ordered newest first."""
    return await runner.list_runs(limit=limit)


@router.get("/api/v1/evals/runs/{run_id}", response_model=EvalRunDetail, tags=["evaluations"])
async def get_eval_run(run_id: int, runner: EvalRunnerDep) -> EvalRunDetail:
    """Retrieve summary metrics and per-case outcomes for a specific evaluation run."""
    return await runner.get_run_detail(run_id)


@router.get("/api/v1/evals/compare", response_model=EvalRunComparison, tags=["evaluations"])
async def compare_eval_runs(
    runner: EvalRunnerDep,
    baseline_id: int = Query(..., ge=1),
    candidate_id: int = Query(..., ge=1),
) -> EvalRunComparison:
    """Compare two evaluation runs side-by-side with metric deltas and case diffs."""
    return await runner.compare_runs(baseline_id=baseline_id, candidate_id=candidate_id)
