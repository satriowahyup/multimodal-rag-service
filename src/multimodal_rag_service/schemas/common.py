"""Shared API envelope and pagination schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Any = None


class ErrorEnvelope(BaseModel):
    error: ErrorDetail
    request_id: str | None = None


class HealthResponse(BaseModel):
    status: str
    version: str
    checks: dict[str, str]
    active_config: dict[str, Any] = Field(default_factory=dict)
