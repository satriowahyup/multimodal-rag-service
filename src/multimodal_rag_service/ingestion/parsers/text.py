"""Plain-text structure-aware parser."""

from __future__ import annotations

import re

from multimodal_rag_service.ingestion.parsers.base import (
    BaseDocumentParser,
    ParsedDocument,
    ParsedElement,
)

_BLANK_SPLIT_RE = re.compile(r"\n\s*\n+")


class TextParser(BaseDocumentParser):
    """Split plain text files along paragraph boundaries preserving reading order."""

    supported_extensions = frozenset({".txt"})
    supported_mime_types = frozenset({"text/plain"})

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        raw_text = file_bytes.decode("utf-8", errors="replace").replace("\r\n", "\n")
        paragraphs = [p.strip() for p in _BLANK_SPLIT_RE.split(raw_text) if p.strip()]
        elements = [
            ParsedElement(
                modality="text",
                page_number=1,
                section_heading=None,
                content=paragraph,
            )
            for paragraph in paragraphs
        ]
        return ParsedDocument(
            filename=filename,
            content_type="text/plain",
            page_count=1,
            elements=elements,
        )
