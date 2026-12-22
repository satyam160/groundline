"""FastAPI application factory, lifespan wiring, and X-Request-ID middleware."""

import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.core.config import Settings, get_settings
from app.core.exceptions import NotFoundError, register_exception_handlers
from app.core.logging import configure_logging, request_id_var
from app.db.pool import create_and_init_pool
from app.eval.runner import EvalRunner
from app.generation.factory import build_embedding_provider, build_generation_provider
from app.generation.query_service import QueryService
from app.ingestion.service import IngestionService
from app.retrieval.service import HybridRetriever

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None, *, skip_lifespan: bool = False) -> FastAPI:
    """Build configured FastAPI application with async DB pool and RAG services."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if skip_lifespan:
            yield
            return

        pool = await create_and_init_pool(cfg)
        embedder = build_embedding_provider(cfg)
        generator = build_generation_provider(cfg)
        retriever = HybridRetriever(pool, embedder, cfg)
        ingestion_service = IngestionService(pool, embedder, cfg)
        query_service = QueryService(pool, retriever, generator, cfg)
        eval_runner = EvalRunner(pool, query_service, cfg, workspace_root=Path.cwd())

        app.state.settings = cfg
        app.state.db_pool = pool
        app.state.ingestion_service = ingestion_service
        app.state.query_service = query_service
        app.state.eval_runner = eval_runner

        logger.info(
            "Groundline API ready",
            extra={
                "env": cfg.env,
                "llm_provider": cfg.llm_provider,
                "embedding_provider": cfg.embedding_provider,
                "embedding_dimensions": cfg.embedding_dimensions,
            },
        )
        try:
            yield
        finally:
            await pool.close()
            logger.info("Database connection pool closed")

    app = FastAPI(
        title="Groundline",
        description="Grounded Technical Documentation RAG Gateway and Retrieval Evaluation Engine",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = cfg

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials="*" not in cfg.cors_origins,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    @app.middleware("http")
    async def request_id_and_access_log_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        incoming_id = request.headers.get("X-Request-ID", "").strip()
        req_id = incoming_id or uuid.uuid4().hex
        request.state.request_id = req_id
        token = request_id_var.set(req_id)
        started = time.perf_counter()

        try:
            response = await call_next(request)
        finally:
            duration_ms = (time.perf_counter() - started) * 1000.0
            request_id_var.reset(token)

        response.headers["X-Request-ID"] = req_id
        logger.info(
            "HTTP request completed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round(duration_ms, 2),
                "req_id": req_id,
            },
        )
        return response

    register_exception_handlers(app)
    app.include_router(router)
    _mount_frontend_if_present(app, cfg)
    return app


def _mount_frontend_if_present(app: FastAPI, cfg: Settings) -> None:
    """Serve built React console from frontend/dist when present in single-container deploys."""
    if not cfg.serve_frontend:
        return
    dist_dir = Path(cfg.frontend_dist_dir).resolve()
    index_file = dist_dir / "index.html"
    if not index_file.is_file():
        return

    assets_dir = dist_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> FileResponse:
        if full_path == "api" or full_path.startswith("api/"):
            raise NotFoundError(f"Endpoint /{full_path} not found.")
        if full_path:
            candidate = (dist_dir / full_path).resolve()
            if candidate.is_relative_to(dist_dir) and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index_file)


app = create_app()
