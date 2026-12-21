"""Async psycopg3 connection pool lifecycle and transaction helpers."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import psycopg
from pgvector.psycopg import register_vector_async
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, PoolTimeout

from app.core.config import Settings
from app.core.exceptions import DatabaseUnavailableError
from app.db.schema import ensure_schema

logger = logging.getLogger(__name__)

DictRow = dict[str, Any]
AsyncDictPool = AsyncConnectionPool[psycopg.AsyncConnection[DictRow]]


async def _configure_connection(conn: psycopg.AsyncConnection[DictRow]) -> None:
    await register_vector_async(conn)


async def create_and_init_pool(settings: Settings) -> AsyncDictPool:
    """Bootstrap pgvector extension + schema before opening the connection pool."""
    # Extension must exist before pooled connections register vector OIDs.
    try:
        async with await psycopg.AsyncConnection.connect(
            conninfo=settings.database_url,
            row_factory=dict_row,
            connect_timeout=10,
        ) as bootstrap_conn:
            await ensure_schema(bootstrap_conn, settings.embedding_dimensions)
    except psycopg.Error as exc:
        raise DatabaseUnavailableError(
            f"Failed to bootstrap PostgreSQL schema: {exc}"
        ) from exc

    pool: AsyncDictPool = AsyncConnectionPool(
        conninfo=settings.database_url,
        min_size=settings.db_pool_min_size,
        max_size=settings.db_pool_max_size,
        open=False,
        configure=_configure_connection,
        kwargs={"row_factory": dict_row},
    )
    try:
        await pool.open(wait=True, timeout=10.0)
    except (PoolTimeout, psycopg.Error) as exc:
        await pool.close()
        raise DatabaseUnavailableError(
            f"Failed to open PostgreSQL connection pool: {exc}"
        ) from exc

    logger.info(
        "Database connection pool opened",
        extra={
            "min_size": settings.db_pool_min_size,
            "max_size": settings.db_pool_max_size,
        },
    )
    return pool


@asynccontextmanager
async def acquire_connection(
    pool: AsyncDictPool,
) -> AsyncIterator[psycopg.AsyncConnection[DictRow]]:
    """Borrow a pooled async connection, mapping pool exhaustion/driver errors to 503."""
    try:
        async with pool.connection(timeout=10.0) as conn:
            yield conn
    except (PoolTimeout, psycopg.OperationalError) as exc:
        raise DatabaseUnavailableError(
            f"Database connection unavailable: {exc}",
            headers={"Retry-After": "2"},
        ) from exc


async def check_database_health(pool: AsyncDictPool) -> tuple[bool, bool]:
    """Verify live database connectivity and pgvector extension presence."""
    async with acquire_connection(pool) as conn:
        cur = await conn.execute(
            "SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname = 'vector') AS has_vector;"
        )
        row = await cur.fetchone()
        has_vector = bool(row["has_vector"]) if row is not None else False
        return True, has_vector
