"""Targeted unit tests covering remaining edge paths for >= 85% backend coverage."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from multimodal_rag_service.config import Settings
from multimodal_rag_service.db.repositories import (
    QueryLogRepository,
    RetrievalRepository,
    RetrievedCandidate,
    _format_pgvector,
)
from multimodal_rag_service.db.session import get_db_session
from multimodal_rag_service.exceptions import StorageError
from multimodal_rag_service.ingestion.chunker import DocumentChunker, count_tokens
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
from multimodal_rag_service.rag.budget import TokenBudgetGuard
from multimodal_rag_service.rag.reranker import LLMReranker, NoOpReranker
from multimodal_rag_service.rag.retriever import evaluate_abstention
from multimodal_rag_service.rag.service import RAGQueryService
from multimodal_rag_service.schemas.common import ErrorDetail, ErrorEnvelope, HealthResponse
from multimodal_rag_service.schemas.query import QueryRequest
from multimodal_rag_service.storage.local import LocalStorageBackend


class _SimpleLLM(BaseLLMProvider):
    provider_name = "gemini"
    model_name = "gemini-4-hydrogen"

    def __init__(self, reply: str = "Grounded answer [1].") -> None:
        self._reply = reply

    async def generate(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        _ = (messages, config)
        return GenerationResult(
            text=self._reply,
            model=self.model_name,
            provider=self.provider_name,
            usage=TokenUsage(input_tokens=80, output_tokens=15),
        )

    async def stream(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> AsyncIterator[StreamChunk]:
        _ = (messages, config)
        yield StreamChunk(delta=self._reply)
        yield StreamChunk(
            done=True,
            usage=TokenUsage(input_tokens=80, output_tokens=15),
            finish_reason="completed",
        )


class _SimpleEmbedder(BaseEmbeddingProvider):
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


def test_chunker_handles_oversized_paragraphs_and_common_schemas() -> None:
    chunker = DocumentChunker(target_tokens=30, max_tokens=45, overlap_tokens=8)
    long_sentence = " ".join(f"word{i}" for i in range(90)) + "."
    from multimodal_rag_service.ingestion.parsers.base import ParsedElement

    chunks = chunker.chunk_text_elements(
        [
            ParsedElement(
                modality="text", page_number=1, section_heading="Intro", content=long_sentence
            ),
            ParsedElement(
                modality="text",
                page_number=1,
                section_heading="Intro",
                content="Second sentence here. Third sentence here. Fourth sentence follows.",
            ),
        ]
    )
    assert len(chunks) >= 3
    assert count_tokens("") == 0

    err = StorageError("disk full")
    assert err.status_code == 500
    env = ErrorEnvelope(error=ErrorDetail(code="X", message="msg"), request_id="r1")
    health = HealthResponse(status="ok", version="0.1.0", checks={"database": "ok"})
    assert env.error.code == "X" and health.status == "ok"


async def test_budget_truncation_reranker_noop_and_abstention_branches(tmp_path: Path) -> None:
    storage = LocalStorageBackend(tmp_path)
    huge_text = " ".join(f"token{i}" for i in range(400))
    cand = RetrievedCandidate(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename="big.pdf",
        page_number=1,
        modality="text",
        section_heading=None,
        content=huge_text,
        token_count=450,
        vector_score=0.15,
        fts_score=0.01,
        rrf_score=0.01,
    )

    # Top-1 chunk exceeding budget gets safely truncated instead of dropped
    guard = TokenBudgetGuard(max_context_tokens=50)
    res = await guard.apply([cand], storage=storage, attach_images=False)
    assert len(res.selected_chunks) == 1
    assert count_tokens(res.selected_chunks[0].content) <= 50

    noop_top, noop_usage = await NoOpReranker().rerank("q", [cand], top_n=1)
    assert len(noop_top) == 1 and noop_usage.total_tokens == 0

    # Malformed JSON from reranker falls back cleanly to Stage-1 score
    bad_json_reranker = LLMReranker(_SimpleLLM("not valid json"))
    ranked, _ = await bad_json_reranker.rerank("q", [cand], top_n=1)
    assert ranked[0].rerank_score == pytest.approx(0.15)

    # Abstention branches for empty, fts_only, and hybrid/vector_only
    assert (
        evaluate_abstention(
            candidates=[],
            retrieval_mode="hybrid",
            rerank_threshold=0.35,
            vector_threshold=0.32,
            fts_threshold=0.05,
        )[0]
        is True
    )
    assert (
        evaluate_abstention(
            candidates=[cand],
            retrieval_mode="fts_only",
            rerank_threshold=0.35,
            vector_threshold=0.32,
            fts_threshold=0.05,
        )[0]
        is True
    )
    assert (
        evaluate_abstention(
            candidates=[cand],
            retrieval_mode="hybrid",
            rerank_threshold=0.35,
            vector_threshold=0.32,
            fts_threshold=0.05,
        )[0]
        is True
    )


async def test_query_endpoints_and_repositories_with_mocked_session(tmp_path: Path) -> None:
    assert _format_pgvector([0.5, -0.25]) == "[0.50000000,-0.25000000]"

    # Repository execute + mapping coverage
    row_dict = {
        "chunk_id": uuid.uuid4(),
        "document_id": uuid.uuid4(),
        "filename": "report.pdf",
        "page_number": 2,
        "modality": "table",
        "section_heading": "Revenue",
        "content": "| SKU | Q4 |\n| --- | --- |\n| SKU-1 | 49.2 |",
        "token_count": 18,
        "asset_id": None,
        "asset_storage_key": None,
        "asset_mime_type": None,
        "vector_rank": 1,
        "vector_score": 0.91,
        "fts_rank": 1,
        "fts_score": 0.65,
        "rrf_score": 0.032,
    }

    class _Mappings:
        def all(self) -> list[dict[str, object]]:
            return [row_dict]

    class _ExecResult:
        def mappings(self) -> _Mappings:
            return _Mappings()

    mock_session = AsyncMock()
    mock_session.execute = AsyncMock(return_value=_ExecResult())
    mock_session.add = lambda _obj: None

    repo = RetrievalRepository(mock_session)
    found = await repo.hybrid_search(
        tenant_id="default",
        query_text="SKU-1",
        query_vector=[1.0] + [0.0] * 1535,
        retrieval_mode="hybrid",
    )
    assert len(found) == 1 and found[0].filename == "report.pdf"

    log_repo = QueryLogRepository(mock_session)
    entry = await log_repo.create_log(
        tenant_id="default",
        request_id="req-1",
        query="SKU-1",
        retrieval_mode="hybrid",
        provider="gemini",
        model="gemini-4-hydrogen",
        abstained=False,
        timings_ms={"total_ms": 12.0},
        usage={"total_tokens": 100},
        cost_usd=0.0001,
    )
    assert entry.tenant_id == "default"

    # Exercise synchronous POST /v1/query and POST /v1/query/stream over ASGI
    store = LocalStorageBackend(tmp_path)
    settings = Settings(_env_file=None, storage_local_root=tmp_path)
    app = create_app(
        settings,
        engine=AsyncMock(),
        storage=store,
        embedder_factory=_SimpleEmbedder,
        llm_factory=lambda _p, _m: _SimpleLLM(
            json.dumps({"scores": [{"index": 0, "score": 0.92}]})
            if False
            else "SKU-1 Q4 revenue was 49.2 [1]."
        ),
    )
    app.dependency_overrides[get_db_session] = lambda: mock_session

    # Also test RAGQueryService.query() directly in grounded mode
    svc = RAGQueryService(
        settings=settings,
        session=mock_session,
        storage=store,
        embedder_factory=_SimpleEmbedder,
        llm_factory=lambda _p, _m: _SimpleLLM("SKU-1 Q4 revenue was 49.2 [1]."),
        reranker_factory=lambda _p: NoOpReranker(),
    )
    sync_res = await svc.query(
        tenant_id="default",
        payload=QueryRequest(query="SKU-1", retrieval_mode="hybrid"),
        request_id="req-sync",
    )
    assert sync_res.abstained is False
    assert len(sync_res.citations) == 1

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_sync = await client.post(
                "/v1/query",
                json={"query": "SKU-1", "retrieval_mode": "hybrid"},
            )
            assert r_sync.status_code == 200
            assert r_sync.json()["abstained"] is False

            r_stream = await client.post(
                "/v1/query/stream",
                json={"query": "SKU-1", "retrieval_mode": "hybrid"},
            )
            assert r_stream.status_code == 200
            assert "event: retrieval" in r_stream.text
            assert "event: done" in r_stream.text


async def test_health_endpoint_ok_and_degraded_branches(tmp_path: Path) -> None:
    from sqlalchemy.exc import OperationalError

    class _OkConn:
        async def __aenter__(self) -> _OkConn:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def execute(self, _stmt: object) -> None:
            return None

        async def scalar(self, _stmt: object) -> bool:
            return True

    class _OkEngine:
        def connect(self) -> _OkConn:
            return _OkConn()

        async def dispose(self) -> None:
            return None

    class _BrokenEngine:
        def connect(self) -> object:
            raise OperationalError("SELECT 1", {}, Exception("db down"))

        async def dispose(self) -> None:
            return None

    class _BrokenStorage(LocalStorageBackend):
        async def health_check(self) -> None:
            raise OSError("disk read-only")

    settings = Settings(_env_file=None, storage_local_root=tmp_path)
    ok_app = create_app(
        settings,
        engine=_OkEngine(),  # type: ignore[arg-type]
        storage=LocalStorageBackend(tmp_path),
    )
    async with ok_app.router.lifespan_context(ok_app):
        transport = httpx.ASGITransport(app=ok_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "ok"
            assert body["checks"] == {"database": "ok", "pgvector": "ok", "storage": "ok"}
            assert body["active_config"]["embedding_dimensions"] == 1536

    bad_app = create_app(
        settings,
        engine=_BrokenEngine(),  # type: ignore[arg-type]
        storage=_BrokenStorage(tmp_path),
    )
    async with bad_app.router.lifespan_context(bad_app):
        transport = httpx.ASGITransport(app=bad_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")
            assert resp.status_code == 503
            body = resp.json()
            assert body["status"] == "unhealthy"
            assert body["checks"]["database"] == "unhealthy"
            assert body["checks"]["storage"] == "unhealthy"
