"""Real PostgreSQL 17 E2E integration tests for ingestion, dedup, assets, and tenant isolation."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import httpx
import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import create_async_engine
from tests.fixtures.builders import build_sample_multimodal_pdf, build_sample_scanned_pdf

from multimodal_rag_service.config import Settings
from multimodal_rag_service.db.models import Document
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


class _DeterministicVLM(BaseLLMProvider):
    provider_name = "gemini"
    model_name = "gemini-3.5-flash-lite"

    async def generate(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        _ = config
        prompt = messages[-1].combined_text()
        if "Transcribe scanned page" in prompt:
            text = (
                "# Scanned Compliance Note\n\n"
                "| SLA Code | Target |\n| --- | --- |\n| SLA-901 | 99.98% |"
            )
        else:
            text = json.dumps(
                {
                    "chart_type": "Bar Chart",
                    "title": "APAC Operating Margin (Q1-Q4 2026)",
                    "subtitle": "",
                    "axes_and_units": "X: Quarter, Y: Operating Margin (%)",
                    "data_points": ["Q1=12.4%", "Q2=18.9%", "Q3=24.8%", "Q4=27.1%"],
                    "key_trends": "APAC operating margin rose steadily to 27.1% in Q4.",
                }
            )
        return GenerationResult(
            text=text,
            model=self.model_name,
            provider=self.provider_name,
            usage=TokenUsage(input_tokens=120, output_tokens=45),
        )

    async def stream(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> AsyncIterator[StreamChunk]:
        res = await self.generate(messages, config=config)
        yield StreamChunk(delta=res.text)
        yield StreamChunk(done=True, usage=res.usage)


class _HashEmbedder(BaseEmbeddingProvider):
    provider_name = "gemini"
    model_name = "gemini-embedding-2"
    dimensions = 1536
    supports_multimodal = True

    def _encode(self, text: str) -> list[float]:
        vec = [0.001] * self.dimensions
        for token in text.lower().split():
            bucket = abs(hash(token)) % self.dimensions
            vec[bucket] += 1.0
        return l2_normalize(vec)

    async def embed_documents(self, items: Sequence[EmbeddingInput]) -> EmbeddingResult:
        vectors = [self._encode(item.text or "") for item in items]
        img_count = sum(1 for i in items if i.image_bytes is not None)
        return EmbeddingResult(
            vectors=vectors,
            model=self.model_name,
            provider=self.provider_name,
            dimensions=self.dimensions,
            usage=TokenUsage(embedding_tokens=len(items) * 20, image_embeddings=img_count),
        )

    async def embed_query(self, query: str) -> EmbeddingResult:
        return EmbeddingResult(
            vectors=[self._encode(query)],
            model=self.model_name,
            provider=self.provider_name,
            dimensions=self.dimensions,
            usage=TokenUsage(embedding_tokens=8),
        )


@pytest.mark.integration
async def test_e2e_ingestion_dedup_scanned_fallback_and_tenant_isolation(tmp_path: Path) -> None:
    database_url = os.getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set TEST_DATABASE_URL to run PostgreSQL 17 integration tests.")

    engine = create_async_engine(database_url, pool_pre_ping=True)
    storage = LocalStorageBackend(tmp_path)
    settings = Settings(
        _env_file=None,
        database_url=database_url,
        storage_local_root=tmp_path,
        max_scanned_pages_per_doc=2,
    )
    app = create_app(
        settings,
        engine=engine,
        storage=storage,
        caption_llm_factory=_DeterministicVLM,
        embedder_factory=_HashEmbedder,
    )

    tenant_a = f"tenant-a-{uuid.uuid4().hex[:8]}"
    tenant_b = f"tenant-b-{uuid.uuid4().hex[:8]}"
    pdf_bytes = build_sample_multimodal_pdf()
    scanned_bytes = build_sample_scanned_pdf(pages=3)

    try:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. Upload multimodal PDF as tenant A
                r1 = await client.post(
                    "/v1/documents",
                    headers={"X-Tenant-ID": tenant_a},
                    files={"file": ("q4_review.pdf", pdf_bytes, "application/pdf")},
                    data={"metadata": json.dumps({"department": "finance"})},
                )
                assert r1.status_code == 202
                doc_a_id = r1.json()["id"]
                await app.state.ingestion_dispatcher.wait_all()

                # Verify indexed state and modalities
                detail = await client.get(
                    f"/v1/documents/{doc_a_id}",
                    headers={"X-Tenant-ID": tenant_a},
                )
                assert detail.status_code == 200
                body = detail.json()
                assert body["status"] == "indexed"
                assert body["modality_counts"]["text"] >= 1
                assert body["modality_counts"]["table"] >= 1
                assert body["modality_counts"]["chart"] == 1

                # 2. Same tenant re-upload returns 200 deduplicated=True
                r_dup = await client.post(
                    "/v1/documents",
                    headers={"X-Tenant-ID": tenant_a},
                    files={"file": ("renamed_copy.pdf", pdf_bytes, "application/pdf")},
                )
                assert r_dup.status_code == 200
                assert r_dup.json()["deduplicated"] is True
                assert r_dup.json()["id"] == doc_a_id

                # 3. Different tenant upload creates isolated document
                r_b = await client.post(
                    "/v1/documents",
                    headers={"X-Tenant-ID": tenant_b},
                    files={"file": ("q4_review.pdf", pdf_bytes, "application/pdf")},
                )
                assert r_b.status_code == 202
                assert r_b.json()["id"] != doc_a_id
                await app.state.ingestion_dispatcher.wait_all()

                # 4. Inspect chart chunk & verify asset tenant isolation
                chunks_resp = await client.get(
                    f"/v1/documents/{doc_a_id}/chunks",
                    params={"modality": "chart"},
                    headers={"X-Tenant-ID": tenant_a},
                )
                assert chunks_resp.status_code == 200
                chart_items = chunks_resp.json()["items"]
                assert len(chart_items) == 1
                asset_url = chart_items[0]["image_url"]
                assert asset_url is not None

                ok_asset = await client.get(asset_url, headers={"X-Tenant-ID": tenant_a})
                assert ok_asset.status_code == 200
                assert ok_asset.headers["content-type"] == "image/png"
                assert "etag" in ok_asset.headers
                assert ok_asset.content.startswith(b"\x89PNG")

                forbidden_asset = await client.get(asset_url, headers={"X-Tenant-ID": tenant_b})
                assert forbidden_asset.status_code == 404

                # 5. Scanned PDF fallback honors MAX_SCANNED_PAGES_PER_DOC=2
                r_scan = await client.post(
                    "/v1/documents",
                    headers={"X-Tenant-ID": tenant_a},
                    files={"file": ("scanned.pdf", scanned_bytes, "application/pdf")},
                )
                assert r_scan.status_code == 202
                scan_id = r_scan.json()["id"]
                await app.state.ingestion_dispatcher.wait_all()

                scan_detail = await client.get(
                    f"/v1/documents/{scan_id}",
                    headers={"X-Tenant-ID": tenant_a},
                )
                assert scan_detail.json()["status"] == "indexed"
                assert scan_detail.json()["ingestion_meta"]["scanned_pages_processed"] == 2
                assert scan_detail.json()["ingestion_meta"]["scanned_pages_truncated"] == 1

                # 6. Delete cascades cleanly and removes stored files
                del_resp = await client.delete(
                    f"/v1/documents/{doc_a_id}",
                    headers={"X-Tenant-ID": tenant_a},
                )
                assert del_resp.status_code == 204
                gone_asset = await client.get(asset_url, headers={"X-Tenant-ID": tenant_a})
                assert gone_asset.status_code == 404
    finally:
        async with app.state.session_factory() as session:
            await session.execute(
                delete(Document).where(Document.tenant_id.in_([tenant_a, tenant_b]))
            )
            await session.commit()
        await engine.dispose()
