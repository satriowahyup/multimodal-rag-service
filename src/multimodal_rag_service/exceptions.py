"""Application exceptions and consistent HTTP error response helpers."""

from __future__ import annotations

from typing import Any


class ServiceError(Exception):
    """An expected application error safe to represent in the public API."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "service_error",
        status_code: int = 400,
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details


class StorageError(ServiceError):
    """Storage operation failed."""

    def __init__(self, message: str, *, details: Any = None) -> None:
        super().__init__(
            message,
            code="storage_error",
            status_code=500,
            details=details,
        )


class ProviderConfigurationError(ServiceError):
    """Invalid or incomplete LLM/embedding provider configuration."""

    def __init__(self, message: str, *, provider: str | None = None, details: Any = None) -> None:
        merged_details = dict(details) if isinstance(details, dict) else {}
        if provider is not None:
            merged_details.setdefault("provider", provider)
        super().__init__(
            message,
            code="provider_configuration_error",
            status_code=400,
            details=merged_details or None,
        )


def _map_upstream_status(upstream_status_code: int | None) -> int:
    if upstream_status_code == 429:
        return 429
    if upstream_status_code == 504:
        return 504
    if upstream_status_code in (503, 529):
        return 503
    return 502


class ProviderError(ServiceError):
    """Upstream LLM or embedding provider request failed."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        upstream_status_code: int | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
        details: Any = None,
    ) -> None:
        merged_details = dict(details) if isinstance(details, dict) else {}
        merged_details["provider"] = provider
        if upstream_status_code is not None:
            merged_details["upstream_status_code"] = upstream_status_code
        super().__init__(
            message,
            code="provider_upstream_error",
            status_code=_map_upstream_status(upstream_status_code),
            details=merged_details,
        )
        self.provider = provider
        self.upstream_status_code = upstream_status_code
        self.retryable = retryable
        self.retry_after = retry_after
