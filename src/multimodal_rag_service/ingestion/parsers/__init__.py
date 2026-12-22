"""Parser registry resolving supported document formats (PDF, DOCX, MD, TXT)."""

from __future__ import annotations

from pathlib import Path

from multimodal_rag_service.ingestion.parsers.base import (
    BaseDocumentParser,
    ParsedDocument,
    ParsedElement,
)
from multimodal_rag_service.ingestion.parsers.docx import DocxParser
from multimodal_rag_service.ingestion.parsers.markdown import MarkdownParser
from multimodal_rag_service.ingestion.parsers.pymupdf import PyMuPDFParser
from multimodal_rag_service.ingestion.parsers.text import TextParser

EXTENSION_TO_MIME: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
}


def resolve_parser(
    *,
    filename: str,
    content_type: str | None = None,
    enable_scanned_page_detection: bool = True,
    max_image_side_px: int = 1600,
) -> BaseDocumentParser | None:
    """Return a matching parser instance for the uploaded filename or MIME type."""
    ext = Path(filename).suffix.lower()
    mime = (content_type or "").split(";")[0].strip().lower()

    if ext == ".pdf" or mime == "application/pdf":
        return PyMuPDFParser(
            enable_scanned_page_detection=enable_scanned_page_detection,
            max_image_side_px=max_image_side_px,
        )
    if ext == ".docx" or mime == (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    ):
        return DocxParser()
    if ext in {".md", ".markdown"} or mime in {"text/markdown", "text/x-markdown"}:
        return MarkdownParser()
    if ext == ".txt" or mime == "text/plain":
        return TextParser()
    return None


__all__ = [
    "EXTENSION_TO_MIME",
    "BaseDocumentParser",
    "DocxParser",
    "MarkdownParser",
    "ParsedDocument",
    "ParsedElement",
    "PyMuPDFParser",
    "TextParser",
    "resolve_parser",
]
