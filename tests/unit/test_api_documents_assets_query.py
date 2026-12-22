"""ASGI & pipeline unit tests for Documents, Assets, Query, and SSE endpoints."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx

from multimodal_rag_service.config import Settings
from multimodal_rag_service.db.models import Document, DocumentChunk, VisualAsset
from multimodal_rag_service.db.session import get_db_session
from multimodal_rag_service.ingestion.pipeline import IngestionDispatcher, IngestionPipeline
from multimodal_rag_service.main import create_app
from multimodal_rag_service.providers.base import (
    BaseEmbeddingProvider,
    BaseLLMProvider,
    EmbeddingInput,
    EmbeddingResult,
    GenerationConfig,
    GenerationResult,
    MultimodalMessage,
    StreamChunk,
    TokenUsage,
    l2_normalize,
)
from multimodal_rag_service.storage.local import LocalStorageBackend
from tests.fixtures.builders import build_chart_png, build_sample_multimodal_pdf


class _FakeScalars:
    def __init__(self, items: list[Any]) -> None:
        self._items = items

    def all(self) -> list[Any]:
        return list(self._items)


class _InMemorySession:
    """Minimal AsyncSession double supporting Document/VisualAsset/DocumentChunk CRUD."""

    def __init__(self) -> None:
        self.docs: dict[uuid.UUID, Document] = {}
        self.assets: dict[uuid.UUID, VisualAsset] = {}
        self.chunks: list[DocumentChunk] = []

    def add(self, obj: Any) -> None:
        now = datetime.now(UTC)
        if isinstance(obj, Document):
            if obj.id is None:
                obj.id = uuid.uuid4()
            obj.created_at = obj.created_at or now
            obj.updated_at = obj.updated_at or now
            obj.chunk_count = obj.chunk_count or 0
            self.docs[obj.id] = obj
        elif isinstance(obj, VisualAsset):
            if obj.id is None:
                obj.id = uuid.uuid4()
            obj.created_at = obj.created_at or now
            self.assets[obj.id] = obj
        elif isinstance(obj, DocumentChunk):
            if obj.id is None:
                obj.id = uuid.uuid4()
            obj.created_at = obj.created_at or now
            self.chunks.append(obj)

    async def commit(self) -> None:
        return None

    async def refresh(self, _obj: Any) -> None:
        return None

    @staticmethod
    def _norm_id(value: Any) -> str:
        return str(value).replace("-", "").lower()

    @staticmethod
    def _find_param(params: dict[str, Any], prefix: str) -> Any:
        for key, value in params.items():
            if key == prefix or key.startswith(f"{prefix}_"):
                return value
        return None

    async def execute(self, stmt: Any, *_args: Any, **_kwargs: Any) -> Any:
        sql = str(stmt)
        params = stmt.compile().params
        if "DELETE FROM document_chunks" in sql:
            doc_id = self._norm_id(self._find_param(params, "document_id"))
            self.chunks = [c for c in self.chunks if self._norm_id(c.document_id) != doc_id]
        elif "DELETE FROM visual_assets" in sql:
            doc_id = self._norm_id(self._find_param(params, "document_id"))
            self.assets = {
                k: v for k, v in self.assets.items() if self._norm_id(v.document_id) != doc_id
            }
        elif "DELETE FROM documents" in sql:
            doc_id = self._norm_id(self._find_param(params, "id"))
            for key in [k for k in self.docs if self._norm_id(k) == doc_id]:
                self.docs.pop(key, None)
            self.chunks = [c for c in self.chunks if self._norm_id(c.document_id) != doc_id]
            self.assets = {
                k: v for k, v in self.assets.items() if self._norm_id(v.document_id) != doc_id
            }
        return AsyncMock()

    async def scalar(self, stmt: Any) -> Any:
        sql = str(stmt)
        params = stmt.compile().params
        if "count(*)" in sql.lower() and "FROM documents" in sql:
            tenant_id = self._find_param(params, "tenant_id")
            return sum(1 for d in self.docs.values() if d.tenant_id == tenant_id)
        if "count(*)" in sql.lower() and "FROM document_chunks" in sql:
            doc_id = self._norm_id(self._find_param(params, "document_id"))
            return sum(1 for c in self.chunks if self._norm_id(c.document_id) == doc_id)
        if "FROM visual_assets" in sql:
            asset_id = self._norm_id(self._find_param(params, "id"))
            tenant_id = self._find_param(params, "tenant_id")
            asset = next(
                (a for k, a in self.assets.items() if self._norm_id(k) == asset_id),
                None,
            )
            if asset is not None and asset.tenant_id == tenant_id:
                return asset
            return None
        if "FROM documents" in sql:
            if "sha256_hash =" in sql:
                tenant_id = self._find_param(params, "tenant_id")
                sha = self._find_param(params, "sha256_hash")
                return next(
                    (
                        d
                        for d in self.docs.values()
                        if d.tenant_id == tenant_id and d.sha256_hash == sha
                    ),
                    None,
                )
            doc_id = self._norm_id(self._find_param(params, "id"))
            tenant_id = self._find_param(params, "tenant_id")
            doc = next((d for k, d in self.docs.items() if self._norm_id(k) == doc_id), None)
            if doc is None:
                return None
            if tenant_id is not None and doc.tenant_id != tenant_id:
                return None
            if "documents.filename" not in sql:
                return doc.id
            return doc
        return None

    async def scalars(self, stmt: Any) -> _FakeScalars:
        sql = str(stmt)
        params = stmt.compile().params
        if "visual_assets.storage_key" in sql:
            doc_id = self._norm_id(self._find_param(params, "document_id"))
            return _FakeScalars(
                [
                    a.storage_key
                    for a in self.assets.values()
                    if self._norm_id(a.document_id) == doc_id
                ]
            )
        if "FROM documents" in sql:
            tenant_id = self._find_param(params, "tenant_id")
            return _FakeScalars([d for d in self.docs.values() if d.tenant_id == tenant_id])
        if "FROM document_chunks" in sql:
            doc_id = self._norm_id(self._find_param(params, "document_id"))
            modality = self._find_param(params, "modality")
            items = [c for c in self.chunks if self._norm_id(c.document_id) == doc_id]
            if modality:
                items = [c for c in items if c.modality == modality]
            return _FakeScalars(items)
        return _FakeScalars([])


class _SessionCtx:
    def __init__(self, session: _InMemorySession) -> None:
        self._session = session

    async def __aenter__(self) -> _InMemorySession:
        return self._session

    async def __aexit__(self, *_args: Any) -> None:
        return None


class _FakeLLM(BaseLLMProvider):
    provider_name = "gemini"
    model_name = "gemini-3.5-flash-lite"

    async def generate(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        _ = (messages, config)
        return GenerationResult(
            text=json.dumps(
                {
                    "chart_type": "Bar Chart",
                    "title": "APAC Operating Margin",
                    "subtitle": "",
                    "axes_and_units": "Quarter vs %",
                    "data_points": ["Q3=24.8%"],
                    "key_trends": "Growing steadily",
                }
            ),
            model=self.model_name,
            provider=self.provider_name,
            usage=TokenUsage(input_tokens=100, output_tokens=30),
        )

    async def stream(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> AsyncIterator[StreamChunk]:
        _ = (messages, config)
        yield StreamChunk(delta="Done.")
        yield StreamChunk(done=True, usage=TokenUsage(input_tokens=10, output_tokens=5))


class _FakeEmbedder(BaseEmbeddingProvider):
    provider_name = "gemini"
    model_name = "gemini-embedding-2"
    dimensions = 1536
    supports_multimodal = True

    async def embed_documents(self, items: Sequence[EmbeddingInput]) -> EmbeddingResult:
        vec = l2_normalize([1.0] + [0.0] * (self.dimensions - 1))
        return EmbeddingResult(
            vectors=[vec for _ in items],
            model=self.model_name,
            provider=self.provider_name,
            dimensions=self.dimensions,
            usage=TokenUsage(embedding_tokens=len(items) * 15, image_embeddings=1),
        )

    async def embed_query(self, query: str) -> EmbeddingResult:
        _ = query
        vec = l2_normalize([1.0] + [0.0] * (self.dimensions - 1))
        return EmbeddingResult(
            vectors=[vec],
            model=self.model_name,
            provider=self.provider_name,
            dimensions=self.dimensions,
            usage=TokenUsage(embedding_tokens=5),
        )


async def test_ingestion_pipeline_and_documents_assets_api_lifecycle(tmp_path: Path) -> None:
    store = LocalStorageBackend(tmp_path)
    mem_session = _InMemorySession()
    settings = Settings(_env_file=None, storage_local_root=tmp_path, max_upload_size_mb=1)

    pipeline = IngestionPipeline(
        settings=settings,
        session_factory=lambda: _SessionCtx(mem_session),  # type: ignore[arg-type]
        storage=store,
        caption_llm_factory=_FakeLLM,
        embedder_factory=_FakeEmbedder,
    )
    dispatcher = IngestionDispatcher(pipeline, max_concurrency=2)

    app = create_app(settings, engine=AsyncMock(), storage=store)
    app.dependency_overrides[get_db_session] = lambda: mem_session

    async with app.router.lifespan_context(app):
        app.state.ingestion_dispatcher = dispatcher
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 415 Unsupported Media Type
            r_bad_ext = await client.post(
                "/v1/documents",
                files={"file": ("script.exe", b"MZ...", "application/octet-stream")},
            )
            assert r_bad_ext.status_code == 415

            # 413 Payload Too Large (> 1 MB)
            r_big = await client.post(
                "/v1/documents",
                files={"file": ("huge.txt", b"a" * (1024 * 1024 + 10), "text/plain")},
            )
            assert r_big.status_code == 413

            # 400 Invalid metadata JSON
            r_bad_meta = await client.post(
                "/v1/documents",
                files={"file": ("ok.txt", b"hello world", "text/plain")},
                data={"metadata": "{not-json"},
            )
            assert r_bad_meta.status_code == 400

            # 202 Accepted upload of multimodal PDF
            pdf_bytes = build_sample_multimodal_pdf()
            r_ok = await client.post(
                "/v1/documents",
                headers={"X-Tenant-ID": "acme"},
                files={"file": ("Q4 Financial Report (Final).pdf", pdf_bytes, "application/pdf")},
                data={"metadata": json.dumps({"year": 2026})},
            )
            assert r_ok.status_code == 202
            doc_id = r_ok.json()["id"]
            await dispatcher.wait_all()

            # Duplicate upload returns 200 deduplicated=true
            r_dup = await client.post(
                "/v1/documents",
                headers={"X-Tenant-ID": "acme"},
                files={"file": ("dup.pdf", pdf_bytes, "application/pdf")},
            )
            assert r_dup.status_code == 200
            assert r_dup.json()["deduplicated"] is True

            # List & detail & chunks
            r_list = await client.get("/v1/documents", headers={"X-Tenant-ID": "acme"})
            assert r_list.status_code == 200
            assert r_list.json()["total"] == 1

            r_get = await client.get(f"/v1/documents/{doc_id}", headers={"X-Tenant-ID": "acme"})
            assert r_get.status_code == 200
            assert r_get.json()["status"] == "indexed"
            assert r_get.json()["modality_counts"]["chart"] == 1

            # Tenant isolation on GET document
            r_other = await client.get(f"/v1/documents/{doc_id}", headers={"X-Tenant-ID": "other"})
            assert r_other.status_code == 404

            # Chunks + visual asset endpoint
            r_chunks = await client.get(
                f"/v1/documents/{doc_id}/chunks",
                params={"modality": "chart"},
                headers={"X-Tenant-ID": "acme"},
            )
            assert r_chunks.status_code == 200
            asset_url = r_chunks.json()["items"][0]["image_url"]
            assert asset_url is not None

            r_img = await client.get(asset_url, headers={"X-Tenant-ID": "acme"})
            assert r_img.status_code == 200
            assert r_img.content.startswith(b"\x89PNG")
            assert "etag" in r_img.headers

            # Tenant isolation on GET visual asset
            r_img_other = await client.get(asset_url, headers={"X-Tenant-ID": "other"})
            assert r_img_other.status_code == 404

            # Delete document & verify cleanup
            r_del = await client.delete(f"/v1/documents/{doc_id}", headers={"X-Tenant-ID": "acme"})
            assert r_del.status_code == 204
            r_gone = await client.get(asset_url, headers={"X-Tenant-ID": "acme"})
            assert r_gone.status_code == 404


async def test_assets_endpoint_rejects_malformed_uuid(tmp_path: Path) -> None:
    store = LocalStorageBackend(tmp_path)
    app = create_app(
        Settings(_env_file=None, storage_local_root=tmp_path), engine=AsyncMock(), storage=store
    )
    _ = build_chart_png()
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/v1/assets/..%2F..%2Fetc%2Fpasswd")
            assert resp.status_code in {404, 422}
