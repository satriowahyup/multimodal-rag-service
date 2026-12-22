"""Heading- and GFM-table-aware Markdown parser."""

from __future__ import annotations

import re

from multimodal_rag_service.ingestion.parsers.base import (
    BaseDocumentParser,
    ParsedDocument,
    ParsedElement,
)

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*\S)\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")


def _looks_like_pipe_row(line: str) -> bool:
    stripped = line.strip()
    return "|" in stripped and len(stripped.replace("|", "").strip()) > 0


class MarkdownParser(BaseDocumentParser):
    """Parse Markdown into heading-scoped text sections and intact GFM table blocks."""

    supported_extensions = frozenset({".md", ".markdown"})
    supported_mime_types = frozenset({"text/markdown", "text/x-markdown"})

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        raw_text = file_bytes.decode("utf-8", errors="replace")
        lines = raw_text.splitlines()

        elements: list[ParsedElement] = []
        heading_stack: list[tuple[int, str]] = []
        text_buffer: list[str] = []

        def _current_heading() -> str | None:
            return " > ".join(t for _lvl, t in heading_stack) or None

        def _flush_text() -> None:
            content = "\n".join(text_buffer).strip()
            text_buffer.clear()
            if content:
                elements.append(
                    ParsedElement(
                        modality="text",
                        page_number=1,
                        section_heading=_current_heading(),
                        content=content,
                    )
                )

        idx = 0
        total = len(lines)
        while idx < total:
            line = lines[idx]

            # Heading transition
            heading_match = _HEADING_RE.match(line)
            if heading_match:
                _flush_text()
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                text_buffer.append(line)
                idx += 1
                continue

            # Intact GFM pipe table detection (header + separator + data rows)
            if (
                idx + 1 < total
                and _looks_like_pipe_row(line)
                and _TABLE_SEP_RE.match(lines[idx + 1])
            ):
                _flush_text()
                table_lines = [line.strip(), lines[idx + 1].strip()]
                idx += 2
                while idx < total and _looks_like_pipe_row(lines[idx]):
                    table_lines.append(lines[idx].strip())
                    idx += 1
                elements.append(
                    ParsedElement(
                        modality="table",
                        page_number=1,
                        section_heading=_current_heading(),
                        content="\n".join(table_lines),
                        metadata={"row_count": max(0, len(table_lines) - 1)},
                    )
                )
                continue

            text_buffer.append(line)
            idx += 1

        _flush_text()
        return ParsedDocument(
            filename=filename,
            content_type="text/markdown",
            page_count=1,
            elements=elements,
        )
