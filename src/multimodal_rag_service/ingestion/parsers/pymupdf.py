"""Zero-GPU layout-aware PDF parser built on PyMuPDF (`fitz`)."""

from __future__ import annotations

import io
import statistics
from typing import Any

import pymupdf
from PIL import Image

from multimodal_rag_service.ingestion.parsers.base import (
    BaseDocumentParser,
    ParsedDocument,
    ParsedElement,
    rows_to_markdown_table,
)

SCANNED_PAGE_CHAR_THRESHOLD = 30
SCANNED_PAGE_RASTER_COVERAGE = 0.60
VECTOR_CLUSTER_PADDING = 8.0
VECTOR_MIN_PRIMITIVES = 4
VECTOR_RENDER_DPI = 200
SCANNED_RENDER_DPI = 150


def _rect_dict(rect: pymupdf.Rect) -> dict[str, float]:
    return {
        "x0": round(float(rect.x0), 2),
        "y0": round(float(rect.y0), 2),
        "x1": round(float(rect.x1), 2),
        "y1": round(float(rect.y1), 2),
    }


def _overlap_ratio(inner: pymupdf.Rect, outer: pymupdf.Rect) -> float:
    area = inner.get_area()
    if area <= 0:
        return 0.0
    inter = inner & outer
    if inter.is_empty:
        return 0.0
    return float(inter.get_area() / area)


def _overlaps_any(rect: pymupdf.Rect, targets: list[pymupdf.Rect], threshold: float = 0.5) -> bool:
    return any(_overlap_ratio(rect, target) >= threshold for target in targets)


def _cap_png_bytes(png_bytes: bytes, max_side: int) -> bytes:
    with Image.open(io.BytesIO(png_bytes)) as img:
        w, h = img.size
        if max(w, h) <= max_side:
            return png_bytes
        scale = max_side / float(max(w, h))
        resized = img.resize(
            (max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS
        )
        out = io.BytesIO()
        resized.save(out, format="PNG", optimize=True)
        return out.getvalue()


def _cluster_vector_rects(
    drawings: list[dict[str, Any]],
    *,
    excluded_rects: list[pymupdf.Rect],
    page_rect: pymupdf.Rect,
) -> list[pymupdf.Rect]:
    """Merge nearby vector drawing primitives into candidate chart/diagram bounding boxes."""
    candidate_boxes: list[tuple[pymupdf.Rect, int]] = []

    for drawing in drawings:
        raw_rect = drawing.get("rect")
        if raw_rect is None:
            continue
        rect = pymupdf.Rect(raw_rect)
        if rect.is_empty or rect.width <= 0 or rect.height <= 0:
            continue
        # Ignore full-page background frames and table borders
        if rect.get_area() >= 0.92 * page_rect.get_area():
            continue
        if _overlaps_any(rect, excluded_rects, threshold=0.6):
            continue
        candidate_boxes.append((rect, 1))

    if not candidate_boxes:
        return []

    clusters: list[tuple[pymupdf.Rect, int]] = []
    for rect, count in candidate_boxes:
        padded = pymupdf.Rect(
            rect.x0 - VECTOR_CLUSTER_PADDING,
            rect.y0 - VECTOR_CLUSTER_PADDING,
            rect.x1 + VECTOR_CLUSTER_PADDING,
            rect.y1 + VECTOR_CLUSTER_PADDING,
        )
        merged_idx: list[int] = []
        for idx, (cluster_rect, _cluster_count) in enumerate(clusters):
            if not (padded & cluster_rect).is_empty:
                merged_idx.append(idx)

        if not merged_idx:
            clusters.append((rect, count))
        else:
            combined = pymupdf.Rect(rect)
            total_count = count
            for idx in reversed(merged_idx):
                c_rect, c_count = clusters.pop(idx)
                combined |= c_rect
                total_count += c_count
            clusters.append((combined, total_count))

    return [
        rect
        for rect, primitive_count in clusters
        if primitive_count >= VECTOR_MIN_PRIMITIVES and rect.width >= 40 and rect.height >= 40
    ]


class PyMuPDFParser(BaseDocumentParser):
    """Layout-aware PDF parser extracting headings, text, GFM tables, charts, and scan pages."""

    supported_extensions = frozenset({".pdf"})
    supported_mime_types = frozenset({"application/pdf"})

    def __init__(
        self,
        *,
        enable_scanned_page_detection: bool = True,
        max_image_side_px: int = 1600,
    ) -> None:
        self._enable_scanned_page_detection = enable_scanned_page_detection
        self._max_image_side_px = max_image_side_px

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        try:
            elements: list[ParsedElement] = []
            scanned_pages: list[int] = []
            heading_stack: list[tuple[int, str]] = []

            for page_idx in range(len(doc)):
                page = doc[page_idx]
                page_number = page_idx + 1

                if self._enable_scanned_page_detection and self._is_scanned_page(page):
                    pix = page.get_pixmap(dpi=SCANNED_RENDER_DPI, alpha=False)
                    png_bytes = _cap_png_bytes(pix.tobytes("png"), self._max_image_side_px)
                    scanned_pages.append(page_number)
                    elements.append(
                        ParsedElement(
                            modality="scanned_page",
                            page_number=page_number,
                            section_heading=self._format_heading(heading_stack),
                            image_bytes=png_bytes,
                            image_mime_type="image/png",
                            bbox=_rect_dict(page.rect),
                            metadata={"source": "scanned_page_candidate"},
                        )
                    )
                    continue

                page_elements = self._parse_digital_page(doc, page, page_number, heading_stack)
                elements.extend(page_elements)

            return ParsedDocument(
                filename=filename,
                content_type="application/pdf",
                page_count=len(doc),
                elements=elements,
                scanned_page_numbers=scanned_pages,
            )
        finally:
            doc.close()

    @staticmethod
    def _is_scanned_page(page: pymupdf.Page) -> bool:
        raw_text = page.get_text("text") or ""
        non_ws_chars = len("".join(raw_text.split()))
        if non_ws_chars >= SCANNED_PAGE_CHAR_THRESHOLD:
            return False

        page_area = float(page.rect.get_area())
        if page_area <= 0:
            return False

        covered_area = 0.0
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            for rect in page.get_image_rects(xref):
                clipped = rect & page.rect
                if not clipped.is_empty:
                    covered_area += float(clipped.get_area())

        return (covered_area / page_area) >= SCANNED_PAGE_RASTER_COVERAGE

    @staticmethod
    def _format_heading(stack: list[tuple[int, str]]) -> str | None:
        if not stack:
            return None
        return " > ".join(title for _level, title in stack)

    def _parse_digital_page(
        self,
        doc: pymupdf.Document,
        page: pymupdf.Page,
        page_number: int,
        heading_stack: list[tuple[int, str]],
    ) -> list[ParsedElement]:
        # 1. Extract tables via PyMuPDF find_tables()
        table_rects: list[pymupdf.Rect] = []
        positioned_elements: list[tuple[float, float, ParsedElement]] = []

        try:
            table_finder = page.find_tables()
            found_tables = list(table_finder.tables) if table_finder is not None else []
        except Exception:
            found_tables = []

        for tbl in found_tables:
            raw_rows = tbl.extract()
            if not raw_rows or len(raw_rows) < 2:
                continue
            md_table = rows_to_markdown_table(raw_rows)
            if not md_table:
                continue
            t_rect = pymupdf.Rect(tbl.bbox)
            table_rects.append(t_rect)
            positioned_elements.append(
                (
                    float(t_rect.y0),
                    float(t_rect.x0),
                    ParsedElement(
                        modality="table",
                        page_number=page_number,
                        section_heading=self._format_heading(heading_stack),
                        content=md_table,
                        bbox=_rect_dict(t_rect),
                        metadata={
                            "row_count": len(raw_rows),
                            "col_count": max(len(r) for r in raw_rows),
                        },
                    ),
                )
            )

        # 2. Extract layout-ordered text blocks excluding table overlaps
        page_dict = page.get_text("dict")
        text_blocks = [b for b in page_dict.get("blocks", []) if b.get("type") == 0]
        all_font_sizes: list[float] = []
        for block in text_blocks:
            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    if str(span.get("text", "")).strip():
                        all_font_sizes.append(float(span.get("size", 11.0)))

        body_size = statistics.median(all_font_sizes) if all_font_sizes else 11.0
        sorted_blocks = sorted(text_blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))

        for block in sorted_blocks:
            b_rect = pymupdf.Rect(block["bbox"])
            if _overlaps_any(b_rect, table_rects, threshold=0.5):
                continue

            lines_text: list[str] = []
            max_span_size = 0.0
            for line in block.get("lines", []):
                spans_text = []
                for span in line.get("spans", []):
                    txt = str(span.get("text", ""))
                    if txt.strip():
                        max_span_size = max(max_span_size, float(span.get("size", body_size)))
                    spans_text.append(txt)
                joined = "".join(spans_text).strip()
                if joined:
                    lines_text.append(joined)

            block_text = "\n".join(lines_text).strip()
            if not block_text:
                continue

            # Detect headings when font size is clearly larger than body text and block is short
            is_heading = (
                max_span_size >= body_size * 1.18
                and len(block_text) <= 180
                and len(lines_text) <= 3
            )
            if is_heading:
                level = 1 if max_span_size >= body_size * 1.45 else 2
                clean_title = " ".join(block_text.split())
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, clean_title))

            positioned_elements.append(
                (
                    float(b_rect.y0),
                    float(b_rect.x0),
                    ParsedElement(
                        modality="text",
                        page_number=page_number,
                        section_heading=self._format_heading(heading_stack),
                        content=block_text,
                        bbox=_rect_dict(b_rect),
                    ),
                )
            )

        # Backfill section heading for tables based on reading order
        positioned_elements.sort(key=lambda item: (item[0], item[1]))
        active_heading: str | None = None
        for _y, _x, elem in positioned_elements:
            if elem.modality == "text" and elem.section_heading:
                active_heading = elem.section_heading
            elif elem.modality == "table" and not elem.section_heading and active_heading:
                elem.section_heading = active_heading

        # 3. Extract embedded raster images
        raster_rects: list[pymupdf.Rect] = []
        seen_xrefs: set[int] = set()
        for img_info in page.get_images(full=True):
            xref = int(img_info[0])
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            rects = page.get_image_rects(xref)
            bbox_rect = rects[0] if rects else page.rect
            raster_rects.append(bbox_rect)
            try:
                extracted = doc.extract_image(xref)
                raw_bytes = bytes(extracted["image"])
                ext = str(extracted.get("ext", "png")).lower()
                mime = f"image/{'jpeg' if ext in {'jpg', 'jpeg'} else ext}"
            except Exception:
                continue
            positioned_elements.append(
                (
                    float(bbox_rect.y0),
                    float(bbox_rect.x0),
                    ParsedElement(
                        modality="chart",
                        page_number=page_number,
                        section_heading=active_heading or self._format_heading(heading_stack),
                        bbox=_rect_dict(bbox_rect),
                        image_bytes=raw_bytes,
                        image_mime_type=mime,
                        metadata={"extraction_method": "embedded_raster"},
                    ),
                )
            )

        # 4. Extract clustered vector charts/diagrams outside tables & existing rasters
        try:
            drawings = page.get_drawings()
        except Exception:
            drawings = []
        vector_rects = _cluster_vector_rects(
            drawings,
            excluded_rects=[*table_rects, *raster_rects],
            page_rect=page.rect,
        )
        for v_rect in vector_rects:
            clipped = v_rect & page.rect
            if clipped.is_empty:
                continue
            pix = page.get_pixmap(clip=clipped, dpi=VECTOR_RENDER_DPI, alpha=False)
            positioned_elements.append(
                (
                    float(clipped.y0),
                    float(clipped.x0),
                    ParsedElement(
                        modality="chart",
                        page_number=page_number,
                        section_heading=active_heading or self._format_heading(heading_stack),
                        bbox=_rect_dict(clipped),
                        image_bytes=pix.tobytes("png"),
                        image_mime_type="image/png",
                        metadata={"extraction_method": "vector_cluster"},
                    ),
                )
            )

        positioned_elements.sort(key=lambda item: (item[0], item[1]))
        return [elem for _y, _x, elem in positioned_elements]
