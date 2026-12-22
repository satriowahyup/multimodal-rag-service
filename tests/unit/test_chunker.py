"""Unit tests for structure-aware text chunker and intact/row-wise Markdown table chunker."""

from __future__ import annotations

from multimodal_rag_service.ingestion.chunker import DocumentChunker
from multimodal_rag_service.ingestion.parsers.base import ParsedElement


def test_text_chunker_does_not_overlap_across_top_level_headings() -> None:
    chunker = DocumentChunker(target_tokens=80, max_tokens=120, overlap_tokens=20)
    # 20 words stay comfortably below max_tokens under both tiktoken BPE and word fallback
    sec1_body = " ".join(f"alpha{i}" for i in range(20))
    sec2_body = " ".join(f"beta{i}" for i in range(20))

    elements = [
        ParsedElement(
            modality="text",
            page_number=1,
            section_heading="1. Finance > Revenue",
            content=sec1_body,
        ),
        ParsedElement(
            modality="text",
            page_number=2,
            section_heading="2. Operations > Uptime",
            content=sec2_body,
        ),
    ]
    chunks = chunker.chunk_text_elements(elements)

    assert len(chunks) == 2
    assert "beta0" not in chunks[0].content
    assert "alpha19" not in chunks[1].content
    assert chunks[0].section_heading == "1. Finance > Revenue"
    assert chunks[1].section_heading == "2. Operations > Uptime"


def test_table_chunker_keeps_normal_table_intact_and_repeats_header_when_oversized() -> None:
    chunker = DocumentChunker(table_max_intact_tokens=2000)
    rows = ["| Code | Region | Revenue |", "| --- | --- | --- |"]
    rows.extend(f"| SKU-{i:03d} | APAC | {10 + i}.5 |" for i in range(12))
    normal_elem = ParsedElement(modality="table", page_number=2, content="\n".join(rows))

    intact = chunker.chunk_table_element(normal_elem)
    assert len(intact) == 1
    assert "SKU-000" in intact[0].content and "SKU-011" in intact[0].content

    # Oversized table splits strictly row-wise with header + separator repeated in every sub-chunk
    small_cap_chunker = DocumentChunker(table_max_intact_tokens=90)
    split_chunks = small_cap_chunker.chunk_table_element(normal_elem)
    assert len(split_chunks) >= 2
    for sub in split_chunks:
        lines = sub.content.splitlines()
        assert lines[0] == "| Code | Region | Revenue |"
        assert lines[1] == "| --- | --- | --- |"
