"""Microsoft Word (`.docx`) layout-ordered parser using `python-docx` with stdlib OOXML fallback."""

from __future__ import annotations

import io
import mimetypes
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile

from multimodal_rag_service.ingestion.parsers.base import (
    BaseDocumentParser,
    ParsedDocument,
    ParsedElement,
    rows_to_markdown_table,
)

_HEADING_RE = re.compile(r"^Heading\s*(\d+)$", re.IGNORECASE)
_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_BLIP_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}blip"
_REL_EMBED_ATTR = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"


def _parse_with_stdlib_ooxml(file_bytes: bytes, filename: str) -> ParsedDocument:
    """Pure-stdlib OOXML `.docx` parser (resilient when native `lxml` DLLs are blocked)."""
    elements: list[ParsedElement] = []
    heading_stack: list[tuple[int, str]] = []
    seen_rids: set[str] = set()

    with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
        rels: dict[str, str] = {}
        if "word/_rels/document.xml.rels" in zf.namelist():
            rels_root = ET.fromstring(zf.read("word/_rels/document.xml.rels"))
            for rel in rels_root:
                rid = rel.attrib.get("Id")
                target = rel.attrib.get("Target")
                if rid and target:
                    rels[rid] = posixpath.normpath(posixpath.join("word", target))

        doc_root = ET.fromstring(zf.read("word/document.xml"))
        body = doc_root.find(f"{_W_NS}body")
        if body is None:
            return ParsedDocument(
                filename=filename,
                content_type=(
                    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
                ),
                page_count=1,
                elements=[],
            )

        for child in body:
            if child.tag == f"{_W_NS}p":
                p_style = child.find(f"{_W_NS}pPr/{_W_NS}pStyle")
                style_val = p_style.attrib.get(f"{_W_NS}val", "") if p_style is not None else ""
                text = "".join(t.text or "" for t in child.iter(f"{_W_NS}t")).strip()

                heading_match = _HEADING_RE.match(style_val)
                if heading_match and text:
                    level = int(heading_match.group(1))
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, " ".join(text.split())))

                current_heading = " > ".join(t for _lvl, t in heading_stack) or None
                if text:
                    elements.append(
                        ParsedElement(
                            modality="text",
                            page_number=1,
                            section_heading=current_heading,
                            content=text,
                        )
                    )

                for blip in child.iter(_BLIP_NS):
                    rel_id = blip.attrib.get(_REL_EMBED_ATTR)
                    if not rel_id or rel_id in seen_rids:
                        continue
                    seen_rids.add(rel_id)
                    media_path = rels.get(rel_id)
                    if not media_path or media_path not in zf.namelist():
                        continue
                    guessed_mime, _ = mimetypes.guess_type(media_path)
                    elements.append(
                        ParsedElement(
                            modality="chart",
                            page_number=1,
                            section_heading=current_heading,
                            image_bytes=zf.read(media_path),
                            image_mime_type=guessed_mime or "image/png",
                            metadata={"extraction_method": "docx_embedded_image"},
                        )
                    )

            elif child.tag == f"{_W_NS}tbl":
                rows: list[list[str]] = []
                for tr in child.findall(f"{_W_NS}tr"):
                    cells: list[str] = []
                    for tc in tr.findall(f"{_W_NS}tc"):
                        cell_text = " ".join(
                            "".join(t.text or "" for t in p.iter(f"{_W_NS}t")).strip()
                            for p in tc.findall(f"{_W_NS}p")
                        ).strip()
                        cells.append(cell_text)
                    rows.append(cells)

                md_table = rows_to_markdown_table(rows)
                if md_table:
                    current_heading = " > ".join(t for _lvl, t in heading_stack) or None
                    elements.append(
                        ParsedElement(
                            modality="table",
                            page_number=1,
                            section_heading=current_heading,
                            content=md_table,
                            metadata={
                                "row_count": len(rows),
                                "col_count": max((len(r) for r in rows), default=0),
                            },
                        )
                    )

    return ParsedDocument(
        filename=filename,
        content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        page_count=1,
        elements=elements,
    )


class DocxParser(BaseDocumentParser):
    """Extract paragraphs, heading breadcrumbs, GFM tables, and embedded images from DOCX."""

    supported_extensions = frozenset({".docx"})
    supported_mime_types = frozenset(
        {
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        }
    )

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        try:
            from docx import Document as DocxDocument
            from docx.oxml.table import CT_Tbl
            from docx.oxml.text.paragraph import CT_P
            from docx.table import Table
            from docx.text.paragraph import Paragraph
        except ImportError:
            return _parse_with_stdlib_ooxml(file_bytes, filename)

        doc = DocxDocument(io.BytesIO(file_bytes))
        elements: list[ParsedElement] = []
        heading_stack: list[tuple[int, str]] = []
        seen_rids: set[str] = set()

        for child in doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                para = Paragraph(child, doc)
                style_name = para.style.name if para.style is not None else ""
                text = para.text.strip()
                heading_match = _HEADING_RE.match(style_name or "")
                if heading_match and text:
                    level = int(heading_match.group(1))
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, " ".join(text.split())))

                current_heading = " > ".join(t for _lvl, t in heading_stack) or None
                if text:
                    elements.append(
                        ParsedElement(
                            modality="text",
                            page_number=1,
                            section_heading=current_heading,
                            content=text,
                        )
                    )

                for blip in child.iter(_BLIP_NS):
                    rel_id = blip.get(_REL_EMBED_ATTR)
                    if not rel_id or rel_id in seen_rids:
                        continue
                    seen_rids.add(rel_id)
                    rel = doc.part.rels.get(rel_id)
                    if rel is None or rel.target_part is None:
                        continue
                    elements.append(
                        ParsedElement(
                            modality="chart",
                            page_number=1,
                            section_heading=current_heading,
                            image_bytes=bytes(rel.target_part.blob),
                            image_mime_type=str(
                                getattr(rel.target_part, "content_type", "image/png")
                            ),
                            metadata={"extraction_method": "docx_embedded_image"},
                        )
                    )

            elif isinstance(child, CT_Tbl):
                table = Table(child, doc)
                rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
                md_table = rows_to_markdown_table(rows)
                if md_table:
                    current_heading = " > ".join(t for _lvl, t in heading_stack) or None
                    elements.append(
                        ParsedElement(
                            modality="table",
                            page_number=1,
                            section_heading=current_heading,
                            content=md_table,
                            metadata={
                                "row_count": len(rows),
                                "col_count": max((len(r) for r in rows), default=0),
                            },
                        )
                    )

        return ParsedDocument(
            filename=filename,
            content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            page_count=1,
            elements=elements,
        )
