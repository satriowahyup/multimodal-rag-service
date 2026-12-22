"""Unit tests for DOCX, Markdown, and Plain-Text parsers."""

from __future__ import annotations

from multimodal_rag_service.ingestion.parsers import (
    DocxParser,
    MarkdownParser,
    TextParser,
    resolve_parser,
)
from tests.fixtures.builders import (
    build_sample_docx,
    build_sample_markdown,
    build_sample_txt,
)


def test_docx_parser_preserves_headings_tables_and_images() -> None:
    parsed = DocxParser().parse(build_sample_docx(), "policy.docx")

    assert parsed.page_count == 1
    modalities = [e.modality for e in parsed.elements]
    assert "text" in modalities
    assert "table" in modalities
    assert "chart" in modalities

    table_elem = next(e for e in parsed.elements if e.modality == "table")
    assert "SEV-1" in table_elem.content
    assert (
        table_elem.section_heading == "Infrastructure Reliability Policy > Incident Response Tiers"
    )


def test_markdown_parser_extracts_headings_and_intact_tables() -> None:
    parsed = MarkdownParser().parse(build_sample_markdown(), "arch.md")

    tables = [e for e in parsed.elements if e.modality == "table"]
    texts = [e for e in parsed.elements if e.modality == "text"]

    assert len(tables) == 1
    assert "| Stage | Target p95 (ms) | Notes |" in tables[0].content
    assert tables[0].section_heading == "Platform Architecture Guide > Latency Targets"
    assert len(texts) >= 2


def test_text_parser_splits_paragraphs_and_resolver_rejects_unknown_extensions() -> None:
    parsed = TextParser().parse(build_sample_txt(), "governance.txt")
    assert len(parsed.elements) == 3
    assert all(e.modality == "text" for e in parsed.elements)

    assert resolve_parser(filename="report.pdf") is not None
    assert resolve_parser(filename="memo.docx") is not None
    assert resolve_parser(filename="readme.md") is not None
    assert resolve_parser(filename="notes.txt") is not None
    assert resolve_parser(filename="malware.exe", content_type="application/octet-stream") is None
