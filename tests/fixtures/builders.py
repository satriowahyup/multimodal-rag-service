"""Deterministic in-memory builders for multimodal PDF, scanned PDF, DOCX, MD, and TXT."""

from __future__ import annotations

import io
import zipfile

import matplotlib
import pymupdf

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw


def build_chart_png(
    *,
    title: str = "APAC Operating Margin (Q1-Q4 2026)",
    labels: tuple[str, ...] = ("Q1", "Q2", "Q3", "Q4"),
    values: tuple[float, ...] = (12.4, 18.9, 24.8, 27.1),
    width_px: int = 640,
    height_px: int = 400,
) -> bytes:
    """Render a crisp matplotlib bar chart PNG with exact value annotations."""
    dpi = 100
    fig, ax = plt.subplots(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    bars = ax.bar(list(labels), list(values), color="#1F4E79", width=0.55)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("Operating Margin (%)")
    ax.set_ylim(0, max(values) * 1.25)
    for bar, val in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.6,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi)
    plt.close(fig)
    return buf.getvalue()


def build_colored_icon_png(width: int, height: int, *, pattern: bool = True) -> bytes:
    """Create a synthetic raster image of arbitrary dimensions (e.g., 48x48 icon or 80x80 logo)."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    if pattern:
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, width // 2, height // 2], fill=(20, 60, 140))
        draw.ellipse([width // 4, height // 4, width - 2, height - 2], fill=(200, 80, 30))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def build_sample_multimodal_pdf() -> bytes:
    """Build a 3-page PDF with text, a small icon, repeated logo, table, and chart."""
    doc = pymupdf.open()
    small_icon = build_colored_icon_png(48, 48, pattern=True)
    repeated_logo = build_colored_icon_png(160, 160, pattern=True)
    chart_png = build_chart_png()

    # Page 1: Title, narrative paragraphs, 48x48 noise icon, and repeated header logo
    p1 = doc.new_page(width=595, height=842)
    p1.insert_image(pymupdf.Rect(460, 20, 560, 120), stream=repeated_logo)
    p1.insert_image(pymupdf.Rect(50, 25, 85, 60), stream=small_icon)
    p1.insert_text((50, 145), "Q4 2026 Enterprise Financial Review", fontsize=20)
    p1.insert_textbox(
        pymupdf.Rect(50, 175, 545, 340),
        "Our regional expansion across APAC accelerated throughout 2026, driven by disciplined "
        "infrastructure cost optimization and enterprise multimodal contract renewals. "
        "Total annual recurring revenue exceeded forecast targets across all core territories.\n\n"
        "Operating leverage improved consistently between Q1 and Q4 while maintaining strict "
        "SLA adherence above 99.95% for mission-critical enterprise workloads.",
        fontsize=11,
    )

    # Page 2: Intact drawn grid table (5 rows x 4 cols) + repeated logo
    p2 = doc.new_page(width=595, height=842)
    p2.insert_image(pymupdf.Rect(460, 20, 560, 120), stream=repeated_logo)
    p2.insert_text((50, 145), "Quarterly SKU Revenue Breakdown", fontsize=18)

    table_data = [
        ["SKU Code", "Region", "Q3 Revenue ($M)", "Q4 Revenue ($M)"],
        ["SKU-AX901", "APAC", "42.5", "49.2"],
        ["SKU-EU404", "EMEA", "38.1", "41.0"],
        ["SKU-NA200", "AMER", "65.0", "71.4"],
        ["TOTAL", "Global", "145.6", "161.6"],
    ]
    x_cols = [50, 170, 280, 410, 540]
    y_top = 180
    row_h = 30
    shape = p2.new_shape()
    for r_idx in range(len(table_data) + 1):
        y = y_top + r_idx * row_h
        shape.draw_line((x_cols[0], y), (x_cols[-1], y))
    for x in x_cols:
        shape.draw_line((x, y_top), (x, y_top + len(table_data) * row_h))
    shape.finish(color=(0, 0, 0), width=1.0)
    shape.commit()

    for r_idx, row in enumerate(table_data):
        y_text = y_top + r_idx * row_h + 20
        for c_idx, cell in enumerate(row):
            p2.insert_text((x_cols[c_idx] + 8, y_text), cell, fontsize=10)

    # Page 3: Matplotlib bar chart (640x400) + repeated logo
    p3 = doc.new_page(width=595, height=842)
    p3.insert_image(pymupdf.Rect(460, 20, 560, 120), stream=repeated_logo)
    p3.insert_text((50, 145), "Regional Performance Visuals", fontsize=18)
    p3.insert_image(pymupdf.Rect(50, 180, 545, 490), stream=chart_png)

    out = doc.tobytes()
    doc.close()
    return out


def build_sample_scanned_pdf(pages: int = 2) -> bytes:
    """Build a raster-only PDF (zero text layer, full-page image) for scan fallback tests."""
    doc = pymupdf.open()
    for page_num in range(1, pages + 1):
        img = Image.new("RGB", (800, 1000), (248, 248, 245))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 40, 760, 140], outline=(30, 30, 30), width=3)
        draw.text((60, 75), f"SCANNED REPORT PAGE {page_num}", fill=(10, 10, 10))
        draw.rectangle([40, 200, 760, 420], outline=(40, 40, 40), width=2)
        draw.text((60, 240), f"SLA-CODE-90{page_num} | Uptime: 99.98%", fill=(20, 20, 20))
        buf = io.BytesIO()
        img.save(buf, format="PNG")

        page = doc.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=buf.getvalue())

    out = doc.tobytes()
    doc.close()
    return out


def build_sample_docx() -> bytes:
    """Build a spec-compliant in-memory DOCX with headings, paragraphs, table, and chart PNG."""
    chart_png = build_chart_png(width_px=400, height_px=260)
    try:
        from docx import Document as DocxDocument

        doc = DocxDocument()
        doc.add_heading("Infrastructure Reliability Policy", level=1)
        doc.add_paragraph("All Tier-1 services must maintain an availability target of 99.95%.")
        doc.add_heading("Incident Response Tiers", level=2)
        table = doc.add_table(rows=3, cols=3)
        headers = ["Severity", "Ack SLA", "Resolution Target"]
        rows = [
            ["SEV-1", "5 minutes", "1 hour"],
            ["SEV-2", "15 minutes", "4 hours"],
        ]
        for c_idx, val in enumerate(headers):
            table.rows[0].cells[c_idx].text = val
        for r_idx, row in enumerate(rows, start=1):
            for c_idx, val in enumerate(row):
                table.rows[r_idx].cells[c_idx].text = val
        doc.add_picture(io.BytesIO(chart_png))
        out = io.BytesIO()
        doc.save(out)
        return out.getvalue()
    except ImportError:
        return _build_stdlib_docx(chart_png)


def _build_stdlib_docx(chart_png: bytes) -> bytes:
    """Pure-stdlib OOXML DOCX builder when `lxml` is unavailable under Windows WDAC."""
    document_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
            xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <w:body>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading1"/></w:pPr>
      <w:r><w:t>Infrastructure Reliability Policy</w:t></w:r>
    </w:p>
    <w:p>
      <w:r><w:t>All Tier-1 services must maintain an availability target of 99.95%.</w:t></w:r>
    </w:p>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading2"/></w:pPr>
      <w:r><w:t>Incident Response Tiers</w:t></w:r>
    </w:p>
    <w:tbl>
      <w:tr>
        <w:tc><w:p><w:r><w:t>Severity</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Ack SLA</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>Resolution Target</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>SEV-1</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>5 minutes</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>1 hour</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:p><w:r><w:t>SEV-2</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>15 minutes</w:t></w:r></w:p></w:tc>
        <w:tc><w:p><w:r><w:t>4 hours</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
    <w:p>
      <w:r><w:drawing><a:blip r:embed="rIdImg1"/></w:drawing></w:r>
    </w:p>
  </w:body>
</w:document>"""
    rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rIdImg1"
    Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image"
    Target="media/chart1.png"/>
</Relationships>"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", document_xml)
        zf.writestr("word/_rels/document.xml.rels", rels_xml)
        zf.writestr("word/media/chart1.png", chart_png)
    return buf.getvalue()


def build_sample_markdown() -> bytes:
    content = (
        "# Platform Architecture Guide\n\n"
        "Hybrid retrieval merges dense vector cosine similarity with lexical BM25/FTS ranking.\n\n"
        "## Latency Targets\n\n"
        "| Stage | Target p95 (ms) | Notes |\n"
        "| --- | --- | --- |\n"
        "| Embedding | 120 | gemini-embedding-2 |\n"
        "| Retrieval | 35 | PostgreSQL 17 HNSW + GIN |\n\n"
        "All queries enforce strict row-level tenant isolation.\n"
    )
    return content.encode("utf-8")


def build_sample_txt() -> bytes:
    content = (
        "Enterprise Data Governance Standard\n\n"
        "Tenant isolation requires every read and write path to scope queries by X-Tenant-ID.\n\n"
        "Retention policies archive inactive workspaces after 365 days.\n"
    )
    return content.encode("utf-8")
