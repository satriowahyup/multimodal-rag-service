"""Abstract document parser contract and normalized element structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

ParsedModality = Literal["text", "table", "chart", "scanned_page"]


@dataclass(slots=True)
class ParsedElement:
    """Single layout-ordered element extracted from a source document."""

    modality: ParsedModality
    page_number: int = 1
    section_heading: str | None = None
    content: str = ""
    bbox: dict[str, float] | None = None
    image_bytes: bytes | None = None
    image_mime_type: str = "image/png"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ParsedDocument:
    """Complete output of parsing a document into ordered multimodal elements."""

    filename: str
    content_type: str
    page_count: int
    elements: list[ParsedElement] = field(default_factory=list)
    scanned_page_numbers: list[int] = field(default_factory=list)


def rows_to_markdown_table(rows: list[list[str | None]]) -> str:
    """Format a 2D cell grid into a clean GitHub-Flavored Markdown table."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cleaned = [
            " ".join(str(cell or "").replace("|", "\\|").splitlines()).strip() for cell in row
        ]
        if any(cleaned):
            cleaned_rows.append(cleaned)

    if not cleaned_rows:
        return ""

    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = padded[0]
    separator = ["---"] * col_count
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for data_row in padded[1:]:
        lines.append("| " + " | ".join(data_row) + " |")
    return "\n".join(lines)


class BaseDocumentParser(ABC):
    """Pluggable document parser interface (ADR-001)."""

    supported_extensions: frozenset[str] = frozenset()
    supported_mime_types: frozenset[str] = frozenset()

    @abstractmethod
    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        """Parse raw bytes into ordered text, table, chart, and scanned-page elements."""
