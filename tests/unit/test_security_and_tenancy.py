"""Tests for optional API-key authentication and tenant validation."""

from __future__ import annotations

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from multimodal_rag_service.api.security import get_tenant_id, require_api_key
from multimodal_rag_service.config import Settings


def _app(settings: Settings) -> FastAPI:
    app = FastAPI()
    app.state.settings = settings

    @app.get("/v1/test", dependencies=[Depends(require_api_key)])
    async def protected_endpoint(tenant_id: str = Depends(get_tenant_id)) -> dict[str, str]:
        return {"tenant_id": tenant_id}

    return app


def test_api_key_is_optional_when_no_keys_are_configured() -> None:
    app = _app(Settings(_env_file=None))

    with TestClient(app) as client:
        response = client.get("/v1/test")

    assert response.status_code == 200
    assert response.json() == {"tenant_id": "default"}


def test_api_key_accepts_header_and_bearer_but_rejects_missing_or_invalid() -> None:
    app = _app(Settings(_env_file=None, api_keys=("key-one", "key-two")))

    with TestClient(app) as client:
        missing = client.get("/v1/test")
        wrong = client.get("/v1/test", headers={"X-API-Key": "wrong"})
        header_key = client.get("/v1/test", headers={"X-API-Key": "key-two"})
        bearer_key = client.get("/v1/test", headers={"Authorization": "Bearer key-one"})

    assert missing.status_code == 401
    assert wrong.status_code == 401
    assert header_key.status_code == 200
    assert bearer_key.status_code == 200


def test_tenant_header_defaults_and_rejects_invalid_values() -> None:
    app = _app(Settings(_env_file=None))

    with TestClient(app) as client:
        default = client.get("/v1/test")
        explicit = client.get("/v1/test", headers={"X-Tenant-ID": "tenant_01"})
        invalid = client.get("/v1/test", headers={"X-Tenant-ID": "../tenant"})

    assert default.json() == {"tenant_id": "default"}
    assert explicit.json() == {"tenant_id": "tenant_01"}
    assert invalid.status_code == 422
