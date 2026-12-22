"""Optional API-key authentication and tenant header validation."""

from __future__ import annotations

import hmac
import re
from collections.abc import AsyncIterator

from fastapi import Depends, Header, HTTPException, Request, status

from multimodal_rag_service.config import Settings
from multimodal_rag_service.logging import bind_request_context, reset_request_context

_TENANT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def get_app_settings(request: Request) -> Settings:
    """Return settings attached to the active application instance."""
    return request.app.state.settings


def _extract_bearer_token(authorization: str | None) -> str | None:
    if authorization is None:
        return None
    scheme, separator, credentials = authorization.partition(" ")
    if not separator or scheme.lower() != "bearer" or not credentials.strip():
        return None
    return credentials.strip()


def validate_api_key(
    *,
    x_api_key: str | None,
    authorization: str | None,
    settings: Settings,
) -> None:
    """Enforce configured keys, accepting X-API-Key or Authorization: Bearer."""
    if not settings.api_keys:
        return

    supplied_key = x_api_key if x_api_key is not None else _extract_bearer_token(authorization)
    matches = False
    if supplied_key:
        for configured_key in settings.api_keys:
            matches = hmac.compare_digest(supplied_key, configured_key) or matches
    if not matches:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )


async def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
    settings: Settings = Depends(get_app_settings),
) -> None:
    """FastAPI dependency for optional API-key protection."""
    validate_api_key(x_api_key=x_api_key, authorization=authorization, settings=settings)


def validate_tenant_id(value: str | None, settings: Settings) -> str:
    """Validate an explicit tenant header or return the configured default."""
    tenant_id = value if value is not None else settings.default_tenant_id
    if not _TENANT_ID_PATTERN.fullmatch(tenant_id):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="X-Tenant-ID must contain only letters, digits, underscores, or hyphens.",
        )
    return tenant_id


async def get_tenant_id(
    request: Request,
    x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
    settings: Settings = Depends(get_app_settings),
) -> AsyncIterator[str]:
    """Provide a validated tenant id and bind it to request-scoped logging context."""
    tenant_id = validate_tenant_id(x_tenant_id, settings)
    tokens = bind_request_context(tenant_id=tenant_id)
    request.state.tenant_id = tenant_id
    try:
        yield tenant_id
    finally:
        reset_request_context(tokens)
