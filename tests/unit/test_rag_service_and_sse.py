"""Unit tests for VisualCaptioner, Scanned-Page cap, LLMReranker, Abstention, and SSE service."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

from multimodal_rag_service.config import Settings
from multimodal_rag_service.db.repositories import RetrievedCandidate
from multimodal_rag_service.ingestion.captioner import VisualCaptioner
from multimodal_rag_service.ingestion.parsers.base import ParsedElement
from multimodal_rag_service.providers.base import (
    BaseEmbeddingProvider,
    BaseLLMProvider,
    EmbeddingInput,
    EmbeddingResult,
    GenerationConfig,
    GenerationResult,
    ImagePart,
    MultimodalMessage,
    StreamChunk,
    TokenUsage,
)
from multimodal_rag_service.rag.reranker import LLMReranker
from multimodal_rag_service.rag.service import RAGQueryService
from multimodal_rag_service.schemas.query import QueryRequest
from multimodal_rag_service.storage.local import LocalStorageBackend
from tests.fixtures.builders import build_chart_png


class _StubLLM(BaseLLMProvider):
    provider_name = "gemini"
    model_name = "gemini-4-hydrogen"

    def __init__(self, responses: list[str], stream_deltas: list[str] | None = None) -> None:
        self._responses = list(responses)
        self._stream_deltas = stream_deltas or ["APAC Q3 ", "margin is 24.8% [1]."]
        self.generate_calls: list[Sequence[MultimodalMessage]] = []
        self.stream_calls: list[Sequence[MultimodalMessage]] = []

    async def generate(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        _ = config
        self.generate_calls.append(messages)
        text = self._responses.pop(0) if self._responses else ""
        return GenerationResult(
            text=text,
            model=self.model_name,
            provider=self.provider_name,
            usage=TokenUsage(input_tokens=150, output_tokens=30),
        )

    async def stream(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> AsyncIterator[StreamChunk]:
        _ = config
        self.stream_calls.append(messages)
        for delta in self._stream_deltas:
            yield StreamChunk(delta=delta)
        yield StreamChunk(
            delta="",
            done=True,
            usage=TokenUsage(input_tokens=180, output_tokens=22),
            finish_reason="completed",
        )


class _StubEmbedder(BaseEmbeddingProvider):
    provider_name = "gemini"
    model_name = "gemini-embedding-2"
    dimensions = 1536
    supports_multimodal = True

    async def embed_documents(self, items: Sequence[EmbeddingInput]) -> EmbeddingResult:
        vec = [1.0] + [0.0] * (self.dimensions - 1)
        return EmbeddingResult(
            vectors=[vec for _ in items],
            model=self.model_name,
            provider=self.provider_name,
            dimensions=self.dimensions,
            usage=TokenUsage(embedding_tokens=len(items) * 10),
        )

    async def embed_query(self, query: str) -> EmbeddingResult:
        _ = query
        vec = [1.0] + [0.0] * (self.dimensions - 1)
        return EmbeddingResult(
            vectors=[vec],
            model=self.model_name,
            provider=self.provider_name,
            dimensions=self.dimensions,
            usage=TokenUsage(embedding_tokens=12),
        )


async def test_captioner_chart_json_and_scanned_page_cost_cap() -> None:
    chart_json = json.dumps(
        {
            "chart_type": "Bar Chart",
            "title": "APAC Operating Margin",
            "subtitle": "FY 2026",
            "axes_and_units": "X: Quarter, Y: Margin (%)",
            "data_points": ["Q1=12.4%", "Q3=24.8%"],
            "key_trends": "Steady margin expansion through Q4.",
        }
    )
    stub = _StubLLM(
        [
            chart_json,
            "# Page 1\n\n| Code | Value |\n| --- | --- |\n| SLA-1 | 99.98% |",
            "# Page 2\n\nScanned narrative text.",
        ]
    )
    captioner = VisualCaptioner(stub, max_scanned_pages_per_doc=2)

    cap = await captioner.caption_chart(build_chart_png(), page_number=3)
    assert "Bar Chart" in cap.caption_text
    assert "Q3=24.8%" in cap.caption_text
    assert cap.structured_json["title"] == "APAC Operating Margin"

    scanned_inputs = [
        ParsedElement(modality="scanned_page", page_number=i, image_bytes=b"\x89PNG\r\n\x1a\nscan")
        for i in range(1, 6)
    ]
    scan_res = await captioner.extract_scanned_pages(scanned_inputs, filename="scan.pdf")
    assert scan_res.pages_processed == 2
    assert scan_res.pages_truncated == 3
    assert any(
        e.modality == "table" and e.metadata["source"] == "vlm_scanned_page"
        for e in scan_res.elements
    )


async def test_rag_service_abstention_guard_skips_generation(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, abstention_rerank_threshold=0.35)
    storage = LocalStorageBackend(tmp_path)
    rerank_llm = _StubLLM([json.dumps({"scores": [{"index": 0, "score": 0.12}]})])
    gen_llm = _StubLLM(["SHOULD NEVER BE CALLED"])

    low_cand = RetrievedCandidate(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename="unrelated.pdf",
        page_number=1,
        modality="text",
        section_heading="HR",
        content="Office lunch hours are 12:00 to 13:00.",
        token_count=12,
        vector_score=0.21,
        rrf_score=0.01,
    )

    fake_session = AsyncMock()
    service = RAGQueryService(
        settings=settings,
        session=fake_session,
        storage=storage,
        embedder_factory=_StubEmbedder,
        llm_factory=lambda _p, _m: gen_llm,
        reranker_factory=lambda _p: LLMReranker(rerank_llm),
    )
    service._retrieval_repo.hybrid_search = AsyncMock(return_value=[low_cand])  # type: ignore[method-assign]
    service._query_log_repo.create_log = AsyncMock()  # type: ignore[method-assign]

    resp = await service.query(
        tenant_id="default",
        payload=QueryRequest(query="What is the boiling point of liquid helium?"),
        request_id="req-abstain",
    )

    assert resp.abstained is True
    assert resp.citations == []
    assert resp.timings_ms.generate_ms == 0.0
    assert len(gen_llm.generate_calls) == 0


async def test_rag_service_stream_attaches_chart_png_and_emits_ordered_sse(tmp_path: Path) -> None:
    settings = Settings(_env_file=None)
    storage = LocalStorageBackend(tmp_path)
    asset_id = uuid.uuid4()
    asset_key = f"tenants/default/assets/{asset_id}/chart.png"
    png_bytes = build_chart_png()
    await storage.put(asset_key, png_bytes)

    chart_cand = RetrievedCandidate(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename="q4_review.pdf",
        page_number=3,
        modality="chart",
        section_heading="APAC Margin",
        content="Chart Type: Bar Chart | Title: APAC Margin | Q3=24.8%",
        token_count=45,
        asset_id=asset_id,
        asset_storage_key=asset_key,
        asset_mime_type="image/png",
        vector_rank=1,
        vector_score=0.89,
        fts_rank=1,
        fts_score=0.52,
        rrf_score=0.032,
    )

    rerank_llm = _StubLLM([json.dumps({"scores": [{"index": 0, "score": 0.96}]})])
    gen_llm = _StubLLM([], stream_deltas=["APAC Q3 margin ", "reached 24.8% [1]."])

    fake_session = AsyncMock()
    service = RAGQueryService(
        settings=settings,
        session=fake_session,
        storage=storage,
        embedder_factory=_StubEmbedder,
        llm_factory=lambda _p, _m: gen_llm,
        reranker_factory=lambda _p: LLMReranker(rerank_llm),
    )
    service._retrieval_repo.hybrid_search = AsyncMock(return_value=[chart_cand])  # type: ignore[method-assign]
    service._query_log_repo.create_log = AsyncMock()  # type: ignore[method-assign]

    events: list[tuple[str, dict[str, Any]]] = [
        ev
        async for ev in service.stream_query(
            tenant_id="default",
            payload=QueryRequest(query="What was APAC margin in Q3?"),
            request_id="req-stream-1",
        )
    ]

    event_names = [name for name, _data in events]
    assert event_names == ["retrieval", "token", "token", "citations", "done"]
    assert events[0][1]["retrieval_debug"]["images_attached"] == 1
    assert len(events[3][1]["citations"]) == 1
    assert events[3][1]["citations"][0]["image_url"] == f"/v1/assets/{asset_id}"
    assert events[4][1]["abstained"] is False
    assert events[4][1]["request_id"] == "req-stream-1"

    # Confirm raw PNG crop bytes were passed into the Multimodal LLM call
    sent_messages = gen_llm.stream_calls[0]
    attached_images = [p for p in sent_messages[1].parts if isinstance(p, ImagePart)]
    assert len(attached_images) == 1
    assert attached_images[0].data == png_bytes
