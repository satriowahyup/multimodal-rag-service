"""Real PostgreSQL 17 integration tests for Hybrid RRF CTE, tenant isolation, and SSE streaming."""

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

from multimodal_rag_service.config import Settings
from multimodal_rag_service.db.models import Document, DocumentChunk, QueryLog
from multimodal_rag_service.db.repositories import RetrievalRepository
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


class _QueryTestLLM(BaseLLMProvider):
    provider_name = "gemini"
    model_name = "gemini-4-hydrogen"

    async def generate(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        _ = config
        user_txt = messages[-1].combined_text()
        if "Candidates:" in user_txt:
            return GenerationResult(
                text=json.dumps({"scores": [{"index": 0, "score": 0.94}]}),
                model=self.model_name,
                provider=self.provider_name,
                usage=TokenUsage(input_tokens=80, output_tokens=20),
            )
        return GenerationResult(
            text="SKU-AX901 Q4 APAC revenue was $49.2M [1].",
            model=self.model_name,
            provider=self.provider_name,
            usage=TokenUsage(input_tokens=150, output_tokens=18),
        )

    async def stream(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> AsyncIterator[StreamChunk]:
        _ = (messages, config)
        yield StreamChunk(delta="SKU-AX901 Q4 ")
        yield StreamChunk(delta="APAC revenue was $49.2M [1].")
        yield StreamChunk(
            done=True,
            usage=TokenUsage(input_tokens=150, output_tokens=18),
            finish_reason="completed",
        )


class _UnitEmbedder(BaseEmbeddingProvider):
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
            usage=TokenUsage(embedding_tokens=10),
        )

    async def embed_query(self, query: str) -> EmbeddingResult:
        _ = query
        vec = l2_normalize([1.0] + [0.0] * (self.dimensions - 1))
        return EmbeddingResult(
            vectors=[vec],
            model=self.model_name,
            provider=self.provider_name,
            dimensions=self.dimensions,
            usage=TokenUsage(embedding_tokens=6),
        )


@pytest.mark.integration
async def test_hybrid_rrf_exact_code_tenant_isolation_and_sse_stream(tmp_path: Path) -> None:
    database_url = os.getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set TEST_DATABASE_URL to run PostgreSQL 17 Hybrid RRF integration tests.")

    engine = create_async_engine(database_url, pool_pre_ping=True)
    storage = LocalStorageBackend(tmp_path)
    settings = Settings(_env_file=None, database_url=database_url, storage_local_root=tmp_path)
    app = create_app(
        settings,
        engine=engine,
        storage=storage,
        embedder_factory=_UnitEmbedder,
        llm_factory=lambda _p, _m: _QueryTestLLM(),
    )

    tenant_a = f"rag-a-{uuid.uuid4().hex[:8]}"
    tenant_b = f"rag-b-{uuid.uuid4().hex[:8]}"

    try:
        async with app.router.lifespan_context(app):
            # Seed Tenant A with two chunks:
            # 1) narrative chunk closer in vector space
            # 2) exact SKU table chunk slightly farther in vector space but exact lexical FTS match
            async with app.state.session_factory() as session:
                doc_id = uuid.uuid4()
                session.add(
                    Document(
                        id=doc_id,
                        tenant_id=tenant_a,
                        filename="financials.pdf",
                        content_type="application/pdf",
                        file_size=1024,
                        sha256_hash=uuid.uuid4().hex * 2,
                        storage_key=f"tenants/{tenant_a}/documents/{doc_id}/financials.pdf",
                        status="indexed",
                        chunk_count=2,
                    )
                )
                vec_close = l2_normalize([1.0, 0.0] + [0.0] * 1534)
                vec_mid = l2_normalize([0.85, 0.52] + [0.0] * 1534)
                session.add_all(
                    [
                        DocumentChunk(
                            document_id=doc_id,
                            tenant_id=tenant_a,
                            chunk_index=0,
                            page_number=1,
                            modality="text",
                            content="General regional commentary on annual cloud revenue.",
                            token_count=12,
                            embedding=vec_close,
                            embedding_model="gemini-embedding-2",
                        ),
                        DocumentChunk(
                            document_id=doc_id,
                            tenant_id=tenant_a,
                            chunk_index=1,
                            page_number=2,
                            modality="table",
                            content=(
                                "| SKU Code | Region | Q4 Revenue |\n"
                                "| --- | --- | --- |\n"
                                "| SKU-AX901 | APAC | 49.2 |"
                            ),
                            token_count=24,
                            embedding=vec_mid,
                            embedding_model="gemini-embedding-2",
                        ),
                    ]
                )
                await session.commit()

                # Direct SQL verification: Hybrid RRF boosts exact SKU-AX901 above vector-only
                repo = RetrievalRepository(session)
                vec_only = await repo.hybrid_search(
                    tenant_id=tenant_a,
                    query_text="SKU-AX901",
                    query_vector=vec_close,
                    retrieval_mode="vector_only",
                    top_k=5,
                )
                hybrid = await repo.hybrid_search(
                    tenant_id=tenant_a,
                    query_text="SKU-AX901",
                    query_vector=vec_close,
                    retrieval_mode="hybrid",
                    top_k=5,
                )
                assert vec_only[0].modality == "text"
                assert hybrid[0].modality == "table"
                assert "SKU-AX901" in hybrid[0].content

                # Hard Tenant Isolation: Tenant B retrieves 0 rows
                tenant_b_hits = await repo.hybrid_search(
                    tenant_id=tenant_b,
                    query_text="SKU-AX901",
                    query_vector=vec_close,
                    retrieval_mode="hybrid",
                    top_k=5,
                )
                assert tenant_b_hits == []

            # HTTP SSE streaming contract test
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                sse_resp = await client.post(
                    "/v1/query/stream",
                    headers={"X-Tenant-ID": tenant_a, "X-Request-ID": "req-sse-int"},
                    json={"query": "SKU-AX901", "retrieval_mode": "hybrid_rerank"},
                )
                assert sse_resp.status_code == 200
                assert sse_resp.headers["x-request-id"] == "req-sse-int"
                assert "text/event-stream" in sse_resp.headers["content-type"]

                events = [
                    line.removeprefix("event: ").strip()
                    for line in sse_resp.text.splitlines()
                    if line.startswith("event:")
                ]
                assert events[0] == "retrieval"
                assert "token" in events
                assert events[-2] == "citations"
                assert events[-1] == "done"
    finally:
        async with app.state.session_factory() as session:
            await session.execute(
                delete(QueryLog).where(QueryLog.tenant_id.in_([tenant_a, tenant_b]))
            )
            await session.execute(
                delete(Document).where(Document.tenant_id.in_([tenant_a, tenant_b]))
            )
            await session.commit()
        await engine.dispose()
