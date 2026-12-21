# FastAPI Async Lifecycle, Middleware, and Error Handling

This guide documents production patterns for FastAPI services built on Python 3.11+ and Pydantic v2, focusing on async resource lifecycles, request correlation, and RFC-7807 error responses.

## Lifespan Context Manager

FastAPI replaces legacy `@app.on_event("startup")` and `@app.on_event("shutdown")` hooks with a single `lifespan` async context manager passed to `FastAPI(lifespan=lifespan)`.

```python
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from fastapi import FastAPI

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    pool = await create_db_pool()
    app.state.db_pool = pool
    try:
        yield
    finally:
        await pool.close()
```

- Resources created before `yield` remain alive for the entire process lifetime and are guaranteed to execute cleanup in the `finally` block during graceful shutdown (`SIGTERM` or `SIGINT`).
- Storing shared clients (database pools, HTTPX clients, provider adapters) on `app.state` avoids module-level global singletons and simplifies test overrides.
- Avoid heavy synchronous work inside the lifespan startup path; keep schema checks idempotent and fast so container readiness probes pass quickly.

## Typed Dependencies with Annotated and Depends

FastAPI recommends `typing.Annotated` with `Depends` so dependency signatures stay reusable across endpoints and static type checkers (`mypy`, `pyright`) infer concrete return types.

```python
from typing import Annotated
from fastapi import Depends, Request

def get_db_pool(request: Request) -> AsyncConnectionPool:
    return request.app.state.db_pool

DbPoolDep = Annotated[AsyncConnectionPool, Depends(get_db_pool)]
```

- Using `Request.app.state` inside a dependency decouples route modules from the application object and eliminates circular imports.
- In `pytest`, `app.dependency_overrides[get_llm_provider] = lambda: fake_provider` swaps external boundaries cleanly without monkeypatching private module attributes.

## Request Tracing with X-Request-ID and ContextVars

To correlate asynchronous log lines across database queries and downstream LLM calls without threading a request object through every function signature, bind the request ID to a `contextvars.ContextVar`.

- Middleware inspects the incoming `X-Request-ID` header; if absent or blank, it generates a UUIDv4 string.
- Store the ID in `request_id_ctx.set(request_id)` and reset the token in a `finally` block (`request_id_ctx.reset(token)`) so pooled async tasks never leak previous request IDs.
- Attach `response.headers["X-Request-ID"] = request_id` on every response, including `4xx` and `5xx` error responses.
- A custom `logging.Filter` or `logging.Formatter` reads `request_id_ctx.get()` and injects `request_id` into every JSON log record automatically.

## Pydantic v2 Validation and Settings

Pydantic v2 compiles validation cores in Rust via `pydantic-core`, changing several v1 conventions:

- Use `model_config = ConfigDict(extra="forbid", frozen=True)` instead of inner `class Config`.
- Use `BaseModel.model_validate(data)` and `BaseModel.model_validate_json(raw)` instead of `parse_obj` and `parse_raw`.
- Configuration management uses `pydantic_settings.BaseSettings` with `SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", case_sensitive=False)` so environment variables override defaults deterministically.

## RFC-7807 Problem Details for HTTP Errors

Returning `application/problem+json` (RFC 7807 / RFC 9457) gives API clients and developer consoles a uniform error contract across validation failures, domain errors, and upstream timeouts.

A standard problem payload includes:

- `type`: URI or stable error code identifier (for example, `urn:groundline:error:upstream-timeout`).
- `title`: short, human-readable summary of the error class.
- `status`: integer HTTP status code (`400`, `404`, `422`, `502`, `504`).
- `detail`: specific explanation for this occurrence without exposing stack traces or secrets.
- `instance`: request path that triggered the error.
- `request_id`: correlation ID matching the `X-Request-ID` response header.

Register handlers for custom domain exceptions, `RequestValidationError`, and `StarletteHTTPException` so even framework-generated `422` errors emit the same JSON envelope.
