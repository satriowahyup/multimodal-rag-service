"""Health endpoint integration test against a real PostgreSQL + pgvector database."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from multimodal_rag_service.config import Settings
from multimodal_rag_service.main import create_app


@pytest.mark.integration
def test_health_checks_database_pgvector_and_storage(tmp_path: Path) -> None:
    database_url = os.getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set TEST_DATABASE_URL to a dedicated PostgreSQL 17 database.")

    settings = Settings(
        _env_file=None,
        database_url=database_url,
        storage_local_root=tmp_path / "storage",
    )
    app = create_app(settings)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["checks"] == {
        "database": "ok",
        "pgvector": "ok",
        "storage": "ok",
    }
