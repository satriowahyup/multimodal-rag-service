"""Smoke and contract tests for Pydantic Settings and structured JSON logging."""

from __future__ import annotations

import asyncio
import io
import json
import logging

import pytest
from pydantic import ValidationError

from multimodal_rag_service import __version__
from multimodal_rag_service.config import Settings, get_settings
from multimodal_rag_service.logging import (
    bind_request_context,
    configure_logging,
    get_logger,
    get_request_id,
    get_tenant_id,
    request_log_context,
    reset_request_context,
)


def test_package_version_is_exposed() -> None:
    assert __version__ == "0.1.0"


def test_settings_defaults_without_env_file(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "API_KEYS",
        "DEFAULT_TENANT_ID",
        "ENABLE_SCANNED_PAGE_VLM_FALLBACK",
        "MAX_SCANNED_PAGES_PER_DOC",
        "LLM_PROVIDER",
        "EMBEDDING_DIMENSIONS",
        "CORS_ORIGINS",
    ):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)

    assert settings.llm_provider == "gemini"
    assert settings.llm_model == "gemini-4-hydrogen"
    assert settings.embedding_provider == "gemini"
    assert settings.embedding_model == "gemini-embedding-2"
    assert settings.embedding_dimensions == 1536
    assert settings.default_tenant_id == "default"
    assert settings.api_keys == ()
    assert settings.auth_enabled is False
    assert settings.enable_scanned_page_vlm_fallback is True
    assert settings.max_scanned_pages_per_doc == 15
    assert settings.max_upload_size_bytes == 50 * 1024 * 1024
    assert settings.active_config_summary() == {
        "llm_provider": "gemini",
        "llm_model": "gemini-4-hydrogen",
        "embedding_provider": "gemini",
        "embedding_model": "gemini-embedding-2",
        "embedding_dimensions": 1536,
    }


def test_settings_parses_env_api_keys_and_cors_formats(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEYS", "key-alpha, key-beta , ")
    monkeypatch.setenv("CORS_ORIGINS", '["https://app.example.com", "http://localhost:5173"]')
    monkeypatch.setenv("DEFAULT_TENANT_ID", "acme_corp-01")
    monkeypatch.setenv("ENABLE_SCANNED_PAGE_VLM_FALLBACK", "false")
    monkeypatch.setenv("MAX_SCANNED_PAGES_PER_DOC", "7")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("LOG_LEVEL", "debug")

    settings = Settings(_env_file=None)

    assert settings.api_keys == ("key-alpha", "key-beta")
    assert settings.auth_enabled is True
    assert "key-alpha" not in repr(settings)
    assert settings.cors_origins == ("https://app.example.com", "http://localhost:5173")
    assert settings.default_tenant_id == "acme_corp-01"
    assert settings.enable_scanned_page_vlm_fallback is False
    assert settings.max_scanned_pages_per_doc == 7
    assert settings.gemini_api_key is None
    assert settings.log_level == "DEBUG"


def test_settings_empty_api_keys_env_disables_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEYS", "   ")
    settings = Settings(_env_file=None)
    assert settings.api_keys == ()
    assert settings.auth_enabled is False


@pytest.mark.parametrize(
    ("overrides", "expected_fragment"),
    [
        ({"default_tenant_id": "invalid tenant!"}, "default_tenant_id"),
        ({"database_url": "sqlite+aiosqlite:///test.db"}, "postgresql+asyncpg://"),
        ({"chunk_overlap_tokens": 500, "chunk_target_tokens": 450}, "chunk_overlap_tokens"),
        ({"chunk_target_tokens": 900, "chunk_max_tokens": 800}, "chunk_target_tokens"),
        ({"retrieval_top_n": 25, "retrieval_top_k": 20}, "retrieval_top_n"),
        (
            {"llm_retry_base_delay_seconds": 10.0, "llm_retry_max_delay_seconds": 5.0},
            "llm_retry_base_delay_seconds",
        ),
        (
            {"retrieval_vector_weight": 0.0, "retrieval_fts_weight": 0.0},
            "retrieval_vector_weight",
        ),
    ],
)
def test_settings_rejects_invalid_configurations(
    overrides: dict[str, object],
    expected_fragment: str,
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None, **overrides)  # type: ignore[arg-type]

    assert expected_fragment in str(exc_info.value)


def test_get_settings_caches_singleton() -> None:
    first = get_settings()
    second = get_settings()
    assert first is second


def test_structured_json_logging_includes_request_and_tenant_context() -> None:
    stream = io.StringIO()
    configure_logging(log_level="INFO", log_format="json", stream=stream)
    logger = get_logger("multimodal_rag_service.test")

    with request_log_context(request_id="req-12345", tenant_id="tenant-alpha"):
        assert get_request_id() == "req-12345"
        assert get_tenant_id() == "tenant-alpha"
        logger.info("document_indexed", document_id="doc-1", chunk_count=12)

    assert get_request_id() is None
    assert get_tenant_id() is None

    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["event"] == "document_indexed"
    assert payload["level"] == "info"
    assert payload["logger"] == "multimodal_rag_service.test"
    assert payload["request_id"] == "req-12345"
    assert payload["tenant_id"] == "tenant-alpha"
    assert payload["document_id"] == "doc-1"
    assert payload["chunk_count"] == 12
    assert "timestamp" in payload


def test_stdlib_logger_inherits_json_formatting_and_correlation_context() -> None:
    stream = io.StringIO()
    configure_logging(log_level="INFO", log_format="json", stream=stream)
    stdlib_logger = logging.getLogger("external.component")

    tokens = bind_request_context(request_id="req-stdlib", tenant_id="tenant-beta")
    try:
        stdlib_logger.warning("upstream_slow_response")
    finally:
        reset_request_context(tokens)

    payload = json.loads(stream.getvalue().strip())
    assert payload["event"] == "upstream_slow_response"
    assert payload["level"] == "warning"
    assert payload["logger"] == "external.component"
    assert payload["request_id"] == "req-stdlib"
    assert payload["tenant_id"] == "tenant-beta"


async def test_logging_contextvars_are_isolated_across_concurrent_tasks() -> None:
    stream = io.StringIO()
    configure_logging(log_level="INFO", log_format="json", stream=stream)
    logger = get_logger("multimodal_rag_service.concurrency")

    async def worker(req_id: str, tenant_id: str) -> None:
        with request_log_context(request_id=req_id, tenant_id=tenant_id):
            await asyncio.sleep(0.01)
            logger.info("task_tick", expected_tenant=tenant_id)

    await asyncio.gather(
        worker("req-a", "tenant-a"),
        worker("req-b", "tenant-b"),
    )

    records = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    assert len(records) == 2
    by_req = {record["request_id"]: record for record in records}
    assert by_req["req-a"]["tenant_id"] == "tenant-a"
    assert by_req["req-a"]["expected_tenant"] == "tenant-a"
    assert by_req["req-b"]["tenant_id"] == "tenant-b"
    assert by_req["req-b"]["expected_tenant"] == "tenant-b"


def test_configure_logging_rejects_invalid_level_or_format() -> None:
    with pytest.raises(ValueError, match="Unsupported log level"):
        configure_logging(log_level="VERBOSE")

    with pytest.raises(ValueError, match="Unsupported log format"):
        configure_logging(log_format="xml")
