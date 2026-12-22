"""Deterministic generator for 3 multimodal enterprise benchmark PDFs."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import pymupdf

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True, slots=True)
class CorpusDocumentSpec:
    """Generated benchmark PDF along with ground-truth chart captions for dry-run evaluation."""

    filename: str
    pdf_bytes: bytes
    chart_captions: dict[int, str]


def _render_bar_chart(
    *,
    title: str,
    ylabel: str,
    labels: list[str],
    values: list[float],
    unit_suffix: str,
    color: str = "#1C4E80",
) -> bytes:
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=100)
    bars = ax.bar(labels, values, color=color, width=0.55)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values) * 1.25)
    for bar, val in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(values) * 0.03,
            f"{val:g}{unit_suffix}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    return buf.getvalue()


def _render_line_chart(
    *,
    title: str,
    ylabel: str,
    labels: list[str],
    values: list[float],
    unit_suffix: str,
) -> bytes:
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=100)
    ax.plot(labels, values, marker="o", linewidth=2.5, color="#B85042")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values) * 1.3)
    for idx, val in enumerate(values):
        ax.annotate(
            f"{val:g}{unit_suffix}",
            (idx, val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    return buf.getvalue()


def _draw_table(page: pymupdf.Page, rows: list[list[str]], *, y_top: float = 160.0) -> None:
    col_count = len(rows[0])
    total_width = 495.0
    col_w = total_width / col_count
    x_cols = [50.0 + i * col_w for i in range(col_count + 1)]
    row_h = 28.0

    shape = page.new_shape()
    for r_idx in range(len(rows) + 1):
        y = y_top + r_idx * row_h
        shape.draw_line((x_cols[0], y), (x_cols[-1], y))
    for x in x_cols:
        shape.draw_line((x, y_top), (x, y_top + len(rows) * row_h))
    shape.finish(color=(0, 0, 0), width=1.0)
    shape.commit()

    for r_idx, row in enumerate(rows):
        y_text = y_top + r_idx * row_h + 18.0
        for c_idx, cell in enumerate(row):
            page.insert_text((x_cols[c_idx] + 6.0, y_text), cell, fontsize=9.5)


def _build_annual_financial_review() -> CorpusDocumentSpec:
    doc = pymupdf.open()

    # Page 1: Narrative Text
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 75), "Annual Financial Review FY 2026", fontsize=20)
    p1.insert_textbox(
        pymupdf.Rect(50, 105, 545, 420),
        "Executive Policy and Revenue Recognition:\n"
        "Meridian Cloud Systems recognizes annual enterprise software subscriptions ratably over "
        "the 12-month contract term starting on provisioning date. Multi-year agreements exceeding "
        "$500,000 require Chief Financial Officer sign-off and quarterly audit reconciliation.\n\n"
        "Capital Allocation and Cash Reserve Policy:\n"
        "Treasury policy mandates maintaining a minimum unrestricted liquidity buffer of "
        "$85 million in investment-grade money market instruments. Research and development "
        "investment remained anchored at 22.5% of net revenue throughout fiscal year 2026, "
        "prioritizing multimodal indexing efficiency and hybrid vector storage.",
        fontsize=11,
    )

    # Page 2: Intact SKU Financial Table
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 75), "Quarterly SKU Revenue and Margin Table", fontsize=18)
    _draw_table(
        p2,
        [
            ["SKU Code", "Region", "Q3 Rev ($M)", "Q4 Rev ($M)", "YoY Growth"],
            ["SKU-FIN-101", "APAC", "42.5", "49.2", "+28.4%"],
            ["SKU-FIN-204", "EMEA", "38.1", "41.0", "+14.2%"],
            ["SKU-FIN-309", "AMER", "65.0", "71.4", "+19.6%"],
            ["SKU-FIN-412", "LATAM", "11.8", "14.9", "+31.5%"],
        ],
        y_top=120.0,
    )

    # Page 3: Chart - APAC Operating Margin
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((50, 75), "APAC Operating Margin Performance Chart", fontsize=18)
    chart_png = _render_bar_chart(
        title="APAC Operating Margin (Q1-Q4 2026)",
        ylabel="Operating Margin (%)",
        labels=["Q1", "Q2", "Q3", "Q4"],
        values=[12.4, 18.9, 24.8, 27.1],
        unit_suffix="%",
    )
    p3.insert_image(pymupdf.Rect(50, 120, 545, 430), stream=chart_png)

    pdf_bytes = doc.tobytes()
    doc.close()
    return CorpusDocumentSpec(
        filename="annual_financial_review.pdf",
        pdf_bytes=pdf_bytes,
        chart_captions={
            3: (
                "Chart Type: Bar Chart | Title: APAC Operating Margin (Q1-Q4 2026) | "
                "Axes: X=Quarter (Q1-Q4), Y=Operating Margin (%) | "
                "Data Points: Q1=12.4%, Q2=18.9%, Q3=24.8%, Q4=27.1% | "
                "Key Trends: APAC operating margin expanded steadily across all four quarters, "
                "peaking at 27.1% in Q4 with a 5.9 percentage point jump from Q2 to Q3."
            )
        },
    )


def _build_cloud_reliability_report() -> CorpusDocumentSpec:
    doc = pymupdf.open()

    # Page 1: Narrative Text
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 75), "Cloud Infrastructure Reliability Report 2026", fontsize=20)
    p1.insert_textbox(
        pymupdf.Rect(50, 105, 545, 420),
        "Failover and Multi-Region Disaster Recovery:\n"
        "Production PostgreSQL 17 clusters replicate synchronously across three availability zones "
        "with an automated Recovery Point Objective (RPO) of zero seconds and a Recovery Time "
        "Objective (RTO) under 90 seconds. Chaos failover drills run on the second Tuesday "
        "of every month.\n\n"
        "Post-Incident Blameless Review Policy:\n"
        "Any SEV-1 or SEV-2 incident exceeding 15 minutes of customer impact triggers a mandatory "
        "root-cause analysis published within 48 hours, with corrective action items tracked to "
        "closure inside two engineering sprints.",
        fontsize=11,
    )

    # Page 2: SLA & Incident Code Table
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 75), "Service Tier SLA and Incident Targets", fontsize=18)
    _draw_table(
        p2,
        [
            ["SLA Code", "Service Tier", "Uptime Target", "Ack SLA", "MTTR Cap"],
            ["SLA-CORE-01", "Query Gateway", "99.99%", "5 min", "30 min"],
            ["SLA-ING-02", "Ingestion Pipeline", "99.95%", "10 min", "60 min"],
            ["SLA-VDB-03", "pgvector Primary", "99.99%", "5 min", "20 min"],
            ["SLA-UI-04", "Workbench Edge", "99.90%", "15 min", "120 min"],
        ],
        y_top=120.0,
    )

    # Page 3: Line Chart - Query p95 Latency
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((50, 75), "Hybrid Query p95 Latency Reduction Trend", fontsize=18)
    chart_png = _render_line_chart(
        title="Hybrid Query p95 Latency (Jan-Apr 2026)",
        ylabel="p95 Latency (ms)",
        labels=["Jan", "Feb", "Mar", "Apr"],
        values=[420.0, 315.0, 210.0, 165.0],
        unit_suffix=" ms",
    )
    p3.insert_image(pymupdf.Rect(50, 120, 545, 430), stream=chart_png)

    pdf_bytes = doc.tobytes()
    doc.close()
    return CorpusDocumentSpec(
        filename="cloud_reliability_report.pdf",
        pdf_bytes=pdf_bytes,
        chart_captions={
            3: (
                "Chart Type: Line Chart | Title: Hybrid Query p95 Latency (Jan-Apr 2026) | "
                "Axes: X=Month (Jan-Apr), Y=p95 Latency (ms) | "
                "Data Points: Jan=420 ms, Feb=315 ms, Mar=210 ms, Apr=165 ms | "
                "Key Trends: Query p95 latency dropped 60.7% from 420 ms in Jan to 165 ms in Apr "
                "after HNSW ef_search tuning and single-CTE RRF consolidation."
            )
        },
    )


def _build_product_engineering_roadmap() -> CorpusDocumentSpec:
    doc = pymupdf.open()

    # Page 1: Narrative Text
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((50, 75), "Product Engineering Roadmap 2026-2027", fontsize=20)
    p1.insert_textbox(
        pymupdf.Rect(50, 105, 545, 420),
        "Security and Tenant Boundary Principles:\n"
        "Every enterprise deployment enforces row-level tenant scoping via X-Tenant-ID and "
        "optional constant-time X-API-Key verification. Storage keys are partitioned under "
        "strict tenant prefixes so S3/MinIO lifecycle rules can purge archives independently.\n\n"
        "Zero-GPU Document Processing Strategy:\n"
        "To keep container images lean and startup instantaneous on commodity CPU nodes, PDF "
        "extraction runs on PyMuPDF with a capped Zero-GPU VLM fallback limited to 15 scanned "
        "pages per document by default.",
        fontsize=11,
    )

    # Page 2: Milestone & Budget Table
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((50, 75), "Engineering Workstream Delivery Matrix", fontsize=18)
    _draw_table(
        p2,
        [
            ["Workstream ID", "Owner Team", "Target Quarter", "Budget ($K)", "Status"],
            ["ENG-WS-71", "Retrieval Core", "Q2 2026", "180", "Shipped"],
            ["ENG-WS-72", "Visual Grounding", "Q3 2026", "240", "Shipped"],
            ["ENG-WS-73", "Eval Harness", "Q4 2026", "95", "Active"],
            ["ENG-WS-74", "S3 Tiering", "Q1 2027", "150", "Planned"],
        ],
        y_top=120.0,
    )

    # Page 3: Bar Chart - Inference Cost per 1,000 Queries
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((50, 75), "Model Routing Cost Efficiency Chart", fontsize=18)
    chart_png = _render_bar_chart(
        title="Inference Cost per 1,000 Queries (USD)",
        ylabel="Cost per 1K Queries ($)",
        labels=["Flash-Lite", "Hydrogen", "Sonnet-4.6", "Carbon"],
        values=[0.85, 4.20, 9.60, 14.50],
        unit_suffix="",
        color="#2A7B6F",
    )
    p3.insert_image(pymupdf.Rect(50, 120, 545, 430), stream=chart_png)

    pdf_bytes = doc.tobytes()
    doc.close()
    return CorpusDocumentSpec(
        filename="product_engineering_roadmap.pdf",
        pdf_bytes=pdf_bytes,
        chart_captions={
            3: (
                "Chart Type: Bar Chart | Title: Inference Cost per 1,000 Queries (USD) | "
                "Axes: X=Model Tier, Y=Cost per 1K Queries ($) | "
                "Data Points: Flash-Lite=$0.85, Hydrogen=$4.20, Sonnet-4.6=$9.60, Carbon=$14.50 | "
                "Key Trends: Routing reranking and captioning to Flash-Lite ($0.85/1K) reduces "
                "unit cost by over 94% compared to frontier Carbon ($14.50/1K)."
            )
        },
    )


def build_benchmark_corpus(output_dir: Path | None = None) -> list[CorpusDocumentSpec]:
    """Build all 3 deterministic multimodal PDFs and optionally write them to `output_dir`."""
    specs = [
        _build_annual_financial_review(),
        _build_cloud_reliability_report(),
        _build_product_engineering_roadmap(),
    ]
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        for spec in specs:
            (output_dir / spec.filename).write_bytes(spec.pdf_bytes)
    return specs
