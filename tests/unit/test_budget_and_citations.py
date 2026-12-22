"""Unit tests for TokenBudgetGuard, Visual Grounding prompts, and `[1]..[N]` citations."""

from __future__ import annotations

import uuid
from pathlib import Path

from multimodal_rag_service.db.repositories import RetrievedCandidate
from multimodal_rag_service.providers.base import ImagePart
from multimodal_rag_service.rag.budget import TokenBudgetGuard
from multimodal_rag_service.rag.citations import (
    build_grounded_messages,
    extract_and_bind_citations,
)
from multimodal_rag_service.storage.local import LocalStorageBackend


async def test_budget_guard_caps_tokens_and_max_three_chart_images(tmp_path: Path) -> None:
    storage = LocalStorageBackend(tmp_path)
    candidates: list[RetrievedCandidate] = []
    doc_id = uuid.uuid4()

    for idx in range(5):
        asset_id = uuid.uuid4()
        key = f"tenants/default/assets/{asset_id}/chart.png"
        await storage.put(key, b"\x89PNG\r\n\x1a\n" + bytes([idx]) * 32)
        candidates.append(
            RetrievedCandidate(
                chunk_id=uuid.uuid4(),
                document_id=doc_id,
                filename="report.pdf",
                page_number=idx + 1,
                modality="chart",
                section_heading=f"Section {idx + 1}",
                content=f"Chart {idx + 1} structured caption.",
                token_count=1800,
                asset_id=asset_id,
                asset_storage_key=key,
                asset_mime_type="image/png",
                rrf_score=0.03 - idx * 0.001,
            )
        )

    # 6000 token budget fits 3 chunks (5400 tokens), drops chunks 4 and 5
    guard = TokenBudgetGuard(max_context_tokens=6000, max_attached_images=3)
    res = await guard.apply(candidates, storage=storage, attach_images=True)

    assert len(res.selected_chunks) == 3
    assert len(res.attached_images) == 3
    assert res.dropped_count == 2
    assert candidates[3].dropped_by_budget is True
    assert candidates[4].dropped_by_budget is True

    # Verify visual cap=3 even when token budget allows 5 charts
    wide_guard = TokenBudgetGuard(max_context_tokens=20_000, max_attached_images=3)
    wide_res = await wide_guard.apply(candidates, storage=storage, attach_images=True)
    assert len(wide_res.selected_chunks) == 5
    assert len(wide_res.attached_images) == 3
    assert sum(1 for c in candidates if c.image_attached) == 3


async def test_grounded_prompt_and_citation_validator_ignores_hallucinations(
    tmp_path: Path,
) -> None:
    storage = LocalStorageBackend(tmp_path)
    asset_id = uuid.uuid4()
    key = f"tenants/default/assets/{asset_id}/chart.png"
    await storage.put(key, b"\x89PNG\r\n\x1a\nchart-pixels")

    c1 = RetrievedCandidate(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename="q4.pdf",
        page_number=3,
        modality="chart",
        section_heading="APAC Margin",
        content="Chart Type: Bar Chart | Q3 APAC margin = 24.8%",
        token_count=40,
        asset_id=asset_id,
        asset_storage_key=key,
        asset_mime_type="image/png",
    )
    c2 = RetrievedCandidate(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        filename="q4.pdf",
        page_number=2,
        modality="table",
        section_heading="SKU Breakdown",
        content="| SKU | Q3 |\n| --- | --- |\n| SKU-AX901 | 42.5 |",
        token_count=35,
    )

    guard = TokenBudgetGuard()
    budget_res = await guard.apply([c1, c2], storage=storage, attach_images=True)
    messages = build_grounded_messages(
        "What is Q3 APAC margin?",
        budget_res.selected_chunks,
        budget_res.attached_images,
    )

    assert len(messages) == 2
    image_parts = [p for p in messages[1].parts if isinstance(p, ImagePart)]
    assert len(image_parts) == 1
    assert image_parts[0].data == b"\x89PNG\r\n\x1a\nchart-pixels"

    citations, invalid = extract_and_bind_citations(
        "APAC Q3 margin reached 24.8% [1] and SKU-AX901 hit 42.5M [2][99].",
        [c1, c2],
    )
    assert invalid == [99]
    assert [c.citation_index for c in citations] == [1, 2]
    assert citations[0].image_url == f"/v1/assets/{asset_id}"
    assert citations[1].image_url is None
