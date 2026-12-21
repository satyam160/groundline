"""Typed FastAPI dependency accessors resolved via app.state."""

from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings
from app.db.pool import AsyncDictPool
from app.eval.runner import EvalRunner
from app.generation.query_service import QueryService
from app.ingestion.service import IngestionService


def get_settings_dep(request: Request) -> Settings:
    return request.app.state.settings  # type: ignore[no-any-return]


def get_db_pool_dep(request: Request) -> AsyncDictPool:
    return request.app.state.db_pool  # type: ignore[no-any-return]


def get_ingestion_service_dep(request: Request) -> IngestionService:
    return request.app.state.ingestion_service  # type: ignore[no-any-return]


def get_query_service_dep(request: Request) -> QueryService:
    return request.app.state.query_service  # type: ignore[no-any-return]


def get_eval_runner_dep(request: Request) -> EvalRunner:
    return request.app.state.eval_runner  # type: ignore[no-any-return]


SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
DbPoolDep = Annotated[AsyncDictPool, Depends(get_db_pool_dep)]
IngestionServiceDep = Annotated[IngestionService, Depends(get_ingestion_service_dep)]
QueryServiceDep = Annotated[QueryService, Depends(get_query_service_dep)]
EvalRunnerDep = Annotated[EvalRunner, Depends(get_eval_runner_dep)]
