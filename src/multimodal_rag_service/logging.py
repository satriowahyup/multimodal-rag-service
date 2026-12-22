"""Structured JSON logging with `X-Request-ID` and `tenant_id` contextvar correlation."""

from __future__ import annotations

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any, TextIO

import structlog

request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)
tenant_id_ctx: ContextVar[str | None] = ContextVar("tenant_id", default=None)


def get_request_id() -> str | None:
    """Return the active request correlation ID from contextvars."""
    return request_id_ctx.get()


def get_tenant_id() -> str | None:
    """Return the active tenant ID from contextvars."""
    return tenant_id_ctx.get()


def bind_request_context(
    *,
    request_id: str | None = None,
    tenant_id: str | None = None,
) -> dict[str, Token[str | None]]:
    """Bind request_id and/or tenant_id into async-safe contextvars."""
    tokens: dict[str, Token[str | None]] = {}
    if request_id is not None:
        tokens["request_id"] = request_id_ctx.set(request_id)
    if tenant_id is not None:
        tokens["tenant_id"] = tenant_id_ctx.set(tenant_id)
    return tokens


def reset_request_context(tokens: dict[str, Token[str | None]]) -> None:
    """Restore previous contextvar values using tokens from `bind_request_context`."""
    if "request_id" in tokens:
        request_id_ctx.reset(tokens["request_id"])
    if "tenant_id" in tokens:
        tenant_id_ctx.reset(tokens["tenant_id"])


def clear_request_context() -> None:
    """Clear correlation contextvars and structlog bound context."""
    request_id_ctx.set(None)
    tenant_id_ctx.set(None)
    structlog.contextvars.clear_contextvars()


@contextmanager
def request_log_context(
    *,
    request_id: str | None = None,
    tenant_id: str | None = None,
) -> Iterator[None]:
    """Context manager scoping `request_id` and `tenant_id` for a block or task."""
    tokens = bind_request_context(request_id=request_id, tenant_id=tenant_id)
    try:
        yield
    finally:
        reset_request_context(tokens)


def _inject_correlation_context(
    _logger: Any,
    _method_name: str,
    event_dict: dict[str, Any],
) -> dict[str, Any]:
    """Structlog processor injecting `request_id` and `tenant_id` from contextvars."""
    request_id = request_id_ctx.get()
    if request_id is not None and "request_id" not in event_dict:
        event_dict["request_id"] = request_id

    tenant_id = tenant_id_ctx.get()
    if tenant_id is not None and "tenant_id" not in event_dict:
        event_dict["tenant_id"] = tenant_id

    return event_dict


def configure_logging(
    *,
    log_level: str = "INFO",
    log_format: str = "json",
    stream: TextIO | None = None,
) -> None:
    """Configure structlog and stdlib logging with unified structured output."""
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"Unsupported log level: {log_level!r}")

    if log_format not in ("json", "console"):
        raise ValueError(f"Unsupported log format: {log_format!r}. Expected 'json' or 'console'.")

    shared_processors: list[structlog.types.Processor] = [
        structlog.contextvars.merge_contextvars,
        _inject_correlation_context,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]

    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer(sort_keys=True)
        if log_format == "json"
        else structlog.dev.ConsoleRenderer()
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(numeric_level)

    # Prevent duplicate emission from uvicorn / third-party loggers.
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access", "httpx"):
        third_party_logger = logging.getLogger(logger_name)
        third_party_logger.handlers.clear()
        third_party_logger.propagate = True

    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=False,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a structured logger bound to `name`."""
    return structlog.stdlib.get_logger(name)
