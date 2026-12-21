"""Custom exceptions and RFC-7807 Problem Details handlers."""

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import request_id_var


class ProblemDetail(BaseModel):
    """RFC-7807 / RFC-9457 error envelope returned by all API error responses."""

    model_config = ConfigDict(extra="ignore")

    type: str
    title: str
    status: int
    detail: str
    instance: str
    request_id: str
    errors: list[dict[str, Any]] | None = None


class GroundlineError(Exception):
    """Base domain exception mapped to RFC-7807 problem+json."""

    status_code: int = 500
    error_type: str = "urn:groundline:error:internal"
    title: str = "Internal Server Error"

    def __init__(
        self,
        detail: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        title: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(detail)
        self.detail = detail
        if status_code is not None:
            self.status_code = status_code
        if error_type is not None:
            self.error_type = error_type
        if title is not None:
            self.title = title
        self.headers = headers or {}


class ValidationDomainError(GroundlineError):
    status_code = 400
    error_type = "urn:groundline:error:invalid-request"
    title = "Invalid Request"


class NotFoundError(GroundlineError):
    status_code = 404
    error_type = "urn:groundline:error:not-found"
    title = "Resource Not Found"


class ConfigurationError(GroundlineError):
    status_code = 500
    error_type = "urn:groundline:error:configuration"
    title = "Configuration Error"


class DatabaseUnavailableError(GroundlineError):
    status_code = 503
    error_type = "urn:groundline:error:database-unavailable"
    title = "Database Unavailable"


class UpstreamTimeoutError(GroundlineError):
    status_code = 504
    error_type = "urn:groundline:error:upstream-timeout"
    title = "Upstream Provider Timeout"


class UpstreamProviderError(GroundlineError):
    status_code = 502
    error_type = "urn:groundline:error:upstream-provider"
    title = "Upstream Provider Error"


def _problem_response(
    request: Request,
    *,
    status_code: int,
    error_type: str,
    title: str,
    detail: str,
    errors: list[dict[str, Any]] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    req_id = getattr(request.state, "request_id", None) or request_id_var.get()
    payload = ProblemDetail(
        type=error_type,
        title=title,
        status=status_code,
        detail=detail,
        instance=str(request.url.path),
        request_id=req_id,
        errors=errors,
    )
    response_headers = {"X-Request-ID": req_id}
    if headers:
        response_headers.update(headers)
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(exclude_none=True),
        media_type="application/problem+json",
        headers=response_headers,
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach RFC-7807 handlers for domain, validation, HTTP, and unexpected errors."""

    @app.exception_handler(GroundlineError)
    async def _handle_domain_error(request: Request, exc: GroundlineError) -> JSONResponse:
        return _problem_response(
            request,
            status_code=exc.status_code,
            error_type=exc.error_type,
            title=exc.title,
            detail=exc.detail,
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        sanitized_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "validation error")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return _problem_response(
            request,
            status_code=422,
            error_type="urn:groundline:error:validation",
            title="Request Validation Failed",
            detail="One or more request parameters failed schema validation.",
            errors=sanitized_errors,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _problem_response(
            request,
            status_code=exc.status_code,
            error_type=f"urn:groundline:error:http-{exc.status_code}",
            title="HTTP Error",
            detail=str(exc.detail),
            headers=dict(exc.headers) if exc.headers else None,
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        # Never expose internal tracebacks to API callers; structured logs retain full context.
        return _problem_response(
            request,
            status_code=500,
            error_type="urn:groundline:error:internal",
            title="Internal Server Error",
            detail="An unexpected internal error occurred.",
        )
