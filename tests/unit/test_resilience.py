"""Unit tests for centralized async retry, backoff, jitter, and status classification."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import httpx
import pytest

from multimodal_rag_service.exceptions import ProviderError
from multimodal_rag_service.providers.resilience import (
    RetryPolicy,
    async_retry_with_backoff,
    compute_backoff_delay,
    is_retryable_error,
    parse_retry_after,
)


def test_retry_policy_validation() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError, match="base_delay_seconds"):
        RetryPolicy(base_delay_seconds=0.0)
    with pytest.raises(ValueError, match="max_delay_seconds"):
        RetryPolicy(base_delay_seconds=5.0, max_delay_seconds=2.0)


def test_parse_retry_after_delta_and_http_date() -> None:
    assert parse_retry_after(None) is None
    assert parse_retry_after("   ") is None
    assert parse_retry_after("2.5") == pytest.approx(2.5)
    assert parse_retry_after("-3") == 0.0
    assert parse_retry_after("not-a-date") is None

    future = datetime.now(UTC) + timedelta(seconds=10)
    parsed = parse_retry_after(format_datetime(future))
    assert parsed is not None
    assert 5.0 <= parsed <= 11.0


def test_compute_backoff_delay_full_jitter_and_retry_after_cap() -> None:
    # Deterministic RNG picking midpoint of [0, ceiling]
    delay_attempt_1 = compute_backoff_delay(
        1, base_delay=0.5, max_delay=8.0, rng=lambda lo, hi: (lo + hi) / 2
    )
    delay_attempt_2 = compute_backoff_delay(
        2, base_delay=0.5, max_delay=8.0, rng=lambda lo, hi: (lo + hi) / 2
    )
    delay_attempt_6 = compute_backoff_delay(6, base_delay=0.5, max_delay=8.0, rng=lambda lo, hi: hi)

    assert delay_attempt_1 == pytest.approx(0.25)
    assert delay_attempt_2 == pytest.approx(0.5)
    assert delay_attempt_6 == pytest.approx(8.0)

    assert compute_backoff_delay(1, base_delay=0.5, max_delay=8.0, retry_after=1.75) == 1.75
    assert compute_backoff_delay(1, base_delay=0.5, max_delay=8.0, retry_after=30.0) == 8.0


@pytest.mark.parametrize("status_code", [429, 500, 502, 503, 504, 529])
def test_retryable_status_codes_are_classified_true(status_code: int) -> None:
    req = httpx.Request("POST", "https://api.example.com/v1/test")
    resp = httpx.Response(status_code, request=req)
    exc = httpx.HTTPStatusError("upstream", request=req, response=resp)
    assert is_retryable_error(exc) is True


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422])
def test_non_retryable_status_codes_are_classified_false(status_code: int) -> None:
    exc = ProviderError("bad request", provider="test", upstream_status_code=status_code)
    assert is_retryable_error(exc) is False


async def test_async_retry_succeeds_after_429_with_retry_after() -> None:
    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def flaky_op() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ProviderError(
                "rate limited",
                provider="gemini",
                upstream_status_code=429,
                retryable=True,
                retry_after=1.25,
            )
        if attempts == 2:
            raise httpx.ReadTimeout("timed out")
        return "ok"

    result = await async_retry_with_backoff(
        flaky_op,
        policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.5, max_delay_seconds=8.0),
        provider="gemini",
        operation_name="test.op",
        sleep_fn=fake_sleep,
        rng=lambda _lo, hi: hi,
    )

    assert result == "ok"
    assert attempts == 3
    assert sleeps == [1.25, 1.0]


async def test_async_retry_fails_fast_on_400_and_401() -> None:
    for status in (400, 401):
        attempts = 0
        sleeps: list[float] = []

        async def op(code: int = status) -> str:
            nonlocal attempts
            attempts += 1
            raise ProviderError(
                "client error",
                provider="anthropic",
                upstream_status_code=code,
                retryable=False,
            )

        with pytest.raises(ProviderError) as exc_info:
            await async_retry_with_backoff(
                op,
                policy=RetryPolicy(max_attempts=3),
                provider="anthropic",
                operation_name="test.fail_fast",
                sleep_fn=lambda s, target=sleeps: _record_sleep(target, s),
            )

        assert exc_info.value.upstream_status_code == status
        assert attempts == 1
        assert sleeps == []


async def test_async_retry_exhausts_budget_on_persistent_503() -> None:
    attempts = 0
    sleeps: list[float] = []

    async def always_503() -> str:
        nonlocal attempts
        attempts += 1
        raise ProviderError(
            "service unavailable",
            provider="gemini",
            upstream_status_code=503,
            retryable=True,
        )

    with pytest.raises(ProviderError) as exc_info:
        await async_retry_with_backoff(
            always_503,
            policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.5, max_delay_seconds=4.0),
            provider="gemini",
            operation_name="test.exhaust",
            sleep_fn=lambda s: _record_sleep(sleeps, s),
            rng=lambda _lo, hi: hi,
        )

    assert exc_info.value.status_code == 503
    assert attempts == 3
    assert sleeps == [0.5, 1.0]


async def _record_sleep(target: list[float], seconds: float) -> None:
    target.append(seconds)
