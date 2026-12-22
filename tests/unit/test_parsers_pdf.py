"""Unit tests for PyMuPDF layout-aware PDF parser and scanned-page detection."""

from __future__ import annotations

from multimodal_rag_service.ingestion.parsers.pymupdf import PyMuPDFParser
from multimodal_rag_service.ingestion.visual_filter import VisualAssetFilter
from tests.fixtures.builders import build_sample_multimodal_pdf, build_sample_scanned_pdf


def test_pymupdf_extracts_text_tables_and_charts_and_filters_noise() -> None:
    pdf_bytes = build_sample_multimodal_pdf()
    parser = PyMuPDFParser(enable_scanned_page_detection=True)

    parsed = parser.parse(pdf_bytes, "q4_review.pdf")

    assert parsed.page_count == 3
    assert parsed.scanned_page_numbers == []

    text_elems = [e for e in parsed.elements if e.modality == "text"]
    table_elems = [e for e in parsed.elements if e.modality == "table"]
    chart_elems = [e for e in parsed.elements if e.modality == "chart"]

    assert any("APAC" in e.content for e in text_elems)
    assert len(table_elems) >= 1
    assert "SKU-AX901" in table_elems[0].content
    assert "| --- |" in table_elems[0].content

    # Table text should not duplicate verbatim into page-2 text stream
    page2_text = " ".join(e.content for e in text_elems if e.page_number == 2)
    assert "SKU-AX901" not in page2_text

    # VisualFilter removes 48x48 icon AND 160x160 repeated logo across 3 pages, keeping only chart
    vfilter = VisualAssetFilter(min_width_px=150, min_height_px=150)
    filtered = vfilter.filter_elements(chart_elems)
    assert len(filtered) == 1
    assert filtered[0].element.page_number == 3
    assert filtered[0].width == 640
    assert filtered[0].height == 400


def test_pymupdf_detects_raster_only_scanned_pages() -> None:
    scanned_bytes = build_sample_scanned_pdf(pages=3)
    parser = PyMuPDFParser(enable_scanned_page_detection=True)

    parsed = parser.parse(scanned_bytes, "scanned_contract.pdf")

    assert parsed.page_count == 3
    assert parsed.scanned_page_numbers == [1, 2, 3]
    scanned_elems = [e for e in parsed.elements if e.modality == "scanned_page"]
    assert len(scanned_elems) == 3
    assert all(e.image_bytes is not None and len(e.image_bytes) > 100 for e in scanned_elems)
