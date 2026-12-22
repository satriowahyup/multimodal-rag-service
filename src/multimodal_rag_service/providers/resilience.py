"""Centralized async retry engine with exponential backoff, full jitter, and Retry-After."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from multimodal_rag_service.exceptions import ProviderError
from multimodal_rag_service.logging import get_logger

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504, 529})
NON_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({400, 401, 403, 404, 422})

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Retry budget and backoff bounds for upstream AI provider requests."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 8.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1.")
        if self.base_delay_seconds <= 0.0:
            raise ValueError("base_delay_seconds must be > 0.")
        if self.max_delay_seconds < self.base_delay_seconds:
            raise ValueError("max_delay_seconds must be >= base_delay_seconds.")


def parse_retry_after(header_value: str | None) -> float | None:
    """Parse an HTTP `Retry-After` header (delta-seconds or HTTP-date) into seconds."""
    if header_value is None:
        return None
    raw = header_value.strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
        return max(0.0, seconds)
    except ValueError:
        pass

    try:
        parsed_dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=UTC)
    delta = (parsed_dt - datetime.now(UTC)).total_seconds()
    return max(0.0, delta)


def extract_status_code(exc: BaseException) -> int | None:
    """Extract an HTTP status code from provider, httpx, or SDK exceptions."""
    if isinstance(exc, ProviderError):
        return exc.upstream_status_code
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code

    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val

    response = getattr(exc, "response", None)
    if response is not None:
        status = getattr(response, "status_code", None)
        if isinstance(status, int):
            return status
    return None


def extract_retry_after(exc: BaseException) -> float | None:
    """Extract parsed `Retry-After` delay in seconds from an exception if available."""
    if isinstance(exc, ProviderError) and exc.retry_after is not None:
        return max(0.0, exc.retry_after)

    response: Any = None
    if isinstance(exc, httpx.HTTPStatusError):
        response = exc.response
    else:
        response = getattr(exc, "response", None)

    headers = getattr(response, "headers", None)
    if headers is None:
        return None

    try:
        raw_header = headers.get("retry-after") or headers.get("Retry-After")
    except AttributeError:
        return None
    return parse_retry_after(raw_header)


def is_retryable_error(exc: BaseException) -> bool:
    """Classify whether an upstream error should be retried."""
    if isinstance(
        exc,
        (
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
            TimeoutError,
            ConnectionError,
        ),
    ):
        return True

    if isinstance(exc, ProviderError):
        if exc.upstream_status_code is not None:
            if exc.upstream_status_code in NON_RETRYABLE_STATUS_CODES:
                return False
            if exc.upstream_status_code in RETRYABLE_STATUS_CODES:
                return True
        return exc.retryable

    status_code = extract_status_code(exc)
    if status_code is not None:
        if status_code in NON_RETRYABLE_STATUS_CODES:
            return False
        return status_code in RETRYABLE_STATUS_CODES

    return False


def compute_backoff_delay(
    attempt: int,
    *,
    base_delay: float,
    max_delay: float,
    retry_after: float | None = None,
    rng: Callable[[float, float], float] = random.uniform,
) -> float:
    """Compute delay using Full Jitter or upstream `Retry-After` (capped at `max_delay`)."""
    if retry_after is not None:
        return min(max(0.0, retry_after), max_delay)

    ceiling = min(max_delay, base_delay * (2 ** max(0, attempt - 1)))
    return max(0.0, float(rng(0.0, ceiling)))


async def async_retry_with_backoff[T](
    operation: Callable[[], Awaitable[T]],
    *,
    policy: RetryPolicy,
    provider: str,
    operation_name: str,
    sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    rng: Callable[[float, float], float] = random.uniform,
) -> T:
    """Execute an async upstream call with bounded exponential backoff + full jitter."""
    last_exc: BaseException | None = None

    for attempt in range(1, policy.max_attempts + 1):
        try:
            return await operation()
        except Exception as exc:
            last_exc = exc
            status_code = extract_status_code(exc)
            retryable = is_retryable_error(exc)

            if not retryable or attempt >= policy.max_attempts:
                logger.warning(
                    "provider_call_failed",
                    provider=provider,
                    operation=operation_name,
                    attempt=attempt,
                    max_attempts=policy.max_attempts,
                    status_code=status_code,
                    retryable=retryable,
                    error=str(exc),
                )
                raise

            retry_after = extract_retry_after(exc)
            delay = compute_backoff_delay(
                attempt,
                base_delay=policy.base_delay_seconds,
                max_delay=policy.max_delay_seconds,
                retry_after=retry_after,
                rng=rng,
            )
            logger.warning(
                "provider_call_retrying",
                provider=provider,
                operation=operation_name,
                attempt=attempt,
                max_attempts=policy.max_attempts,
                status_code=status_code,
                retry_after_seconds=retry_after,
                sleep_seconds=round(delay, 4),
            )
            await sleep_fn(delay)

    assert last_exc is not None  # pragma: no cover - loop always returns or raises
    raise last_exc
