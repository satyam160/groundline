"""Exponential backoff retry with per-attempt asyncio timeout guards."""

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

from app.core.exceptions import UpstreamProviderError, UpstreamTimeoutError

logger = logging.getLogger(__name__)
T = TypeVar("T")


class RetryableProviderError(Exception):
    """Signals a transient upstream error safe to retry with backoff."""


async def retry_async(
    operation: Callable[[], Awaitable[T]],
    *,
    operation_name: str,
    max_attempts: int = 3,
    timeout_seconds: float = 30.0,
    base_delay_seconds: float = 0.5,
    max_delay_seconds: float = 8.0,
) -> T:
    """Execute an async call with timeout bounds and jittered exponential backoff."""
    last_exc: Exception | None = None
    attempts = max(1, max_attempts)

    for attempt in range(1, attempts + 1):
        try:
            return await asyncio.wait_for(operation(), timeout=timeout_seconds)
        except TimeoutError as exc:
            last_exc = exc
            if attempt >= attempts:
                logger.error(
                    "Upstream operation timed out after final attempt",
                    extra={
                        "operation": operation_name,
                        "attempt": attempt,
                        "timeout_s": timeout_seconds,
                    },
                )
                raise UpstreamTimeoutError(
                    f"{operation_name} timed out after {attempts} attempts "
                    f"({timeout_seconds:.1f}s each)."
                ) from exc
        except RetryableProviderError as exc:
            last_exc = exc
            if attempt >= attempts:
                logger.error(
                    "Upstream operation failed after retries",
                    extra={"operation": operation_name, "attempt": attempt, "error": str(exc)},
                )
                raise UpstreamProviderError(
                    f"{operation_name} failed after {attempts} attempts: {exc}"
                ) from exc

        # Decorrelated-style bounded jitter prevents synchronized retry storms.
        backoff = min(max_delay_seconds, base_delay_seconds * (2 ** (attempt - 1)))
        jitter = random.uniform(0.0, backoff * 0.25)
        delay = backoff + jitter
        logger.warning(
            "Transient upstream failure; scheduling retry",
            extra={
                "operation": operation_name,
                "attempt": attempt,
                "max_attempts": attempts,
                "delay_s": round(delay, 3),
                "error": str(last_exc),
            },
        )
        await asyncio.sleep(delay)

    raise UpstreamProviderError(f"{operation_name} exhausted retries: {last_exc}")
