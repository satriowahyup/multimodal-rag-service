"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from multimodal_rag_service.config import get_settings
from multimodal_rag_service.logging import clear_request_context


@pytest.fixture(autouse=True)
def _reset_runtime_state() -> Iterator[None]:
    """Ensure settings cache and logging contextvars stay isolated between tests."""
    get_settings.cache_clear()
    clear_request_context()
    yield
    clear_request_context()
    get_settings.cache_clear()
