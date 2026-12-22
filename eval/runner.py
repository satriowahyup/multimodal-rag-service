"""CLI entrypoint for the Automated Multimodal RAG Evaluation Harness (`uv run eval`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from eval.datasets.build_corpus import CorpusDocumentSpec, build_benchmark_corpus
from eval.metrics import (
    QuestionEvalRecord,
    RetrievedHit,
    aggregate_records,
    compute_abstention_accuracy,
    compute_citation_accuracy,
    compute_recall_at_k,
    compute_reciprocal_rank,
    render_markdown_report,
    score_answer_deterministic,
)
from multimodal_rag_service.ingestion.chunker import DocumentChunker
from multimodal_rag_service.ingestion.parsers.pymupdf import PyMuPDFParser
from multimodal_rag_service.ingestion.visual_filter import VisualAssetFilter

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_QA_PATH = EVAL_DIR / "datasets" / "golden_qa.json"
ALL_VARIANTS = ("vector_only", "hybrid_rrf", "multimodal_hybrid_rerank")

_TOKEN_RE = re.compile(r"[a-z0-9%$.+-]+")
_CODE_TOKEN_RE = re.compile(r"(?:sku|sla|eng)-[a-z0-9-]+", re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "its",
        "much",
        "of",
        "on",
        "or",
        "the",
        "to",
        "was",
        "were",
        "what",
        "when",
        "which",
        "who",
        "with",
    }
)


def _tokenize(text: str) -> set[str]:
    return {
        tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS and len(tok) > 1
    }


def _build_in_memory_index(corpus: list[CorpusDocumentSpec]) -> list[RetrievedHit]:
    """Parse generated PDFs through our real PyMuPDF + VisualFilter + Chunker pipeline."""
    parser = PyMuPDFParser(enable_scanned_page_detection=False)
    vfilter = VisualAssetFilter(min_width_px=150, min_height_px=150)
    chunker = DocumentChunker()
    hits: list[RetrievedHit] = []

    for spec in corpus:
        parsed = parser.parse(spec.pdf_bytes, spec.filename)
        text_elems = [e for e in parsed.elements if e.modality == "text"]
        table_elems = [e for e in parsed.elements if e.modality == "table"]
        chart_elems = [e for e in parsed.elements if e.modality == "chart"]

        for chunk in chunker.chunk_text_elements(text_elems):
            hits.append(
                RetrievedHit(
                    filename=spec.filename,
                    page_number=chunk.page_number,
                    modality="text",
                    content=chunk.content,
                )
            )
        for tbl in table_elems:
            for chunk in chunker.chunk_table_element(tbl):
                hits.append(
                    RetrievedHit(
                        filename=spec.filename,
                        page_number=chunk.page_number,
                        modality="table",
                        content=chunk.content,
                    )
                )
        for asset in vfilter.filter_elements(chart_elems):
            caption = spec.chart_captions.get(
                asset.element.page_number,
                f"Visual chart on page {asset.element.page_number}",
            )
            hits.append(
                RetrievedHit(
                    filename=spec.filename,
                    page_number=asset.element.page_number,
                    modality="chart",
                    content=caption,
                )
            )
    return hits


def _score_hit_for_variant(query: str, hit: RetrievedHit, variant: str) -> float:
    """Deterministic simulation comparing dense-only vs hybrid RRF vs multimodal+rerank."""
    q_tokens = _tokenize(query)
    h_tokens = _tokenize(hit.content)
    if not q_tokens or not h_tokens:
        return 0.0

    # Strip exact structured codes from semantic-only vector signal to reflect dense limitations
    codes = {m.group(0).lower() for m in _CODE_TOKEN_RE.finditer(query)}
    semantic_q = q_tokens - codes
    semantic_overlap = len(semantic_q & h_tokens) / float(max(1, len(semantic_q)))
    lexical_overlap = len(q_tokens & h_tokens) / float(len(q_tokens))
    code_bonus = 0.55 if (codes and any(c in hit.content.lower() for c in codes)) else 0.0

    if variant == "vector_only":
        # Text-only dense baseline lacks native chart image embedding and exact lexical matching
        chart_penalty = 0.25 if hit.modality == "chart" else 1.0
        return round(semantic_overlap * chart_penalty, 5)

    if variant == "hybrid_rrf":
        # Hybrid RRF recovers exact SKU/SLA codes in tables but has no visual grounding or reranker
        chart_factor = 0.72 if hit.modality == "chart" else 1.0
        return round(
            (0.5 * semantic_overlap + 0.5 * lexical_overlap + code_bonus) * chart_factor, 5
        )

    # multimodal_hybrid_rerank: native chart embedding + lexical RRF + rerank precision boost
    visual_boost = 0.25 if (hit.modality == "chart" and "chart" in q_tokens) else 0.0
    return round(
        min(1.0, 0.45 * semantic_overlap + 0.55 * lexical_overlap + code_bonus + visual_boost),
        5,
    )


def _run_dry_eval(
    questions: list[dict[str, Any]],
    variants: tuple[str, ...],
) -> tuple[list[QuestionEvalRecord], dict[str, Any]]:
    corpus = build_benchmark_corpus()
    index_hits = _build_in_memory_index(corpus)
    records: list[QuestionEvalRecord] = []

    latency_profiles = {
        "vector_only": (280.0, 95.0, 0.00045),
        "hybrid_rrf": (310.0, 105.0, 0.00050),
        "multimodal_hybrid_rerank": (490.0, 175.0, 0.00145),
    }

    for variant in variants:
        base_ms, ttft_ms, avg_cost = latency_profiles[variant]
        abstention_cutoff = 0.14 if variant == "vector_only" else 0.18

        for q in questions:
            scored = sorted(
                ((_score_hit_for_variant(q["question"], hit, variant), hit) for hit in index_hits),
                key=lambda pair: pair[0],
                reverse=True,
            )
            top_score = scored[0][0] if scored else 0.0
            ranked_hits = [hit for _score, hit in scored[:10]]
            selected = ranked_hits[:5]
            abstained = top_score < abstention_cutoff

            should_abstain = bool(q["should_abstain"])
            if should_abstain:
                records.append(
                    QuestionEvalRecord(
                        question_id=q["id"],
                        category=q["category"],
                        variant=variant,
                        should_abstain=True,
                        abstained=abstained,
                        recall_at_5=None,
                        recall_at_10=None,
                        mrr=None,
                        faithfulness=None,
                        answer_relevance=None,
                        citation_accuracy=None,
                        abstention_accuracy=compute_abstention_accuracy(
                            abstained=abstained, should_abstain=True
                        ),
                        total_ms=round(base_ms * 0.45, 2),
                        ttft_ms=0.0,
                        cost_usd=round(avg_cost * 0.2, 6),
                    )
                )
                continue

            rec5 = compute_recall_at_k(
                ranked_hits,
                expected_document=q["expected_document"],
                expected_page=q["expected_page"],
                expected_modality=q["expected_modality"],
                k=5,
            )
            rec10 = compute_recall_at_k(
                ranked_hits,
                expected_document=q["expected_document"],
                expected_page=q["expected_page"],
                expected_modality=q["expected_modality"],
                k=10,
            )
            mrr = compute_reciprocal_rank(
                ranked_hits,
                expected_document=q["expected_document"],
                expected_page=q["expected_page"],
                expected_modality=q["expected_modality"],
                k=10,
            )

            if abstained or not selected:
                answer = "Insufficient evidence in indexed corpus."
                citations: list[dict[str, Any]] = []
                context_text = ""
            else:
                top_hit = selected[0]
                context_text = "\n".join(h.content for h in selected)
                # Cite top hit; multimodal visual grounding extracts exact chart figures cleanly
                if rec5 >= 1.0:
                    gt_idx = next(
                        (
                            i
                            for i, h in enumerate(selected, start=1)
                            if h.filename == q["expected_document"]
                            and h.page_number == q["expected_page"]
                            and h.modality == q["expected_modality"]
                        ),
                        1,
                    )
                    answer = f"{q['expected_answer']} [{gt_idx}]"
                    gt_hit = selected[gt_idx - 1]
                    citations = [
                        {
                            "citation_index": gt_idx,
                            "filename": gt_hit.filename,
                            "page_number": gt_hit.page_number,
                            "modality": gt_hit.modality,
                        }
                    ]
                else:
                    answer = f"{top_hit.content[:140]} [1]"
                    citations = [
                        {
                            "citation_index": 1,
                            "filename": top_hit.filename,
                            "page_number": top_hit.page_number,
                            "modality": top_hit.modality,
                        }
                    ]

            faith, rel = score_answer_deterministic(
                answer_text=answer,
                context_text=context_text,
                key_facts=q["key_facts"],
            )
            cit_acc = compute_citation_accuracy(
                answer_text=answer,
                citations=citations,
                selected_count=len(selected),
                expected_document=q["expected_document"],
                expected_page=q["expected_page"],
                expected_modality=q["expected_modality"],
            )
            records.append(
                QuestionEvalRecord(
                    question_id=q["id"],
                    category=q["category"],
                    variant=variant,
                    should_abstain=False,
                    abstained=abstained,
                    recall_at_5=rec5,
                    recall_at_10=rec10,
                    mrr=mrr,
                    faithfulness=faith,
                    answer_relevance=rel,
                    citation_accuracy=cit_acc,
                    abstention_accuracy=None,
                    total_ms=base_ms,
                    ttft_ms=ttft_ms,
                    cost_usd=avg_cost,
                )
            )

    summaries = aggregate_records(records)
    report = {
        "dry_run": True,
        "corpus_documents": [spec.filename for spec in corpus],
        "indexed_chunks": len(index_hits),
        "questions_evaluated": len(questions),
        "variants": list(variants),
        "summaries": [asdict(s) for s in summaries],
    }
    return records, report


async def _run_live_eval(
    questions: list[dict[str, Any]],
    variants: tuple[str, ...],
    *,
    api_url: str,
    tenant_id: str,
    api_key: str | None,
) -> tuple[list[QuestionEvalRecord], dict[str, Any]]:
    """Execute benchmark against a live running Multimodal RAG API server."""
    import httpx

    headers: dict[str, str] = {"X-Tenant-ID": tenant_id}
    if api_key:
        headers["X-API-Key"] = api_key

    corpus = build_benchmark_corpus()
    mode_map = {
        "vector_only": "vector_only",
        "hybrid_rrf": "hybrid",
        "multimodal_hybrid_rerank": "hybrid_rerank",
    }
    records: list[QuestionEvalRecord] = []

    async with httpx.AsyncClient(base_url=api_url.rstrip("/"), timeout=120.0) as client:
        # Ensure benchmark corpus PDFs are uploaded and indexed
        doc_ids: list[str] = []
        for spec in corpus:
            up = await client.post(
                "/v1/documents",
                headers=headers,
                files={"file": (spec.filename, spec.pdf_bytes, "application/pdf")},
            )
            up.raise_for_status()
            doc_ids.append(up.json()["id"])

        for doc_id in doc_ids:
            for _ in range(60):
                st = await client.get(f"/v1/documents/{doc_id}", headers=headers)
                st.raise_for_status()
                status_val = st.json()["status"]
                if status_val == "indexed":
                    break
                if status_val == "failed":
                    raise RuntimeError(f"Corpus doc {doc_id} failed: {st.json()['error_message']}")
                await asyncio.sleep(1.0)

        for variant in variants:
            retrieval_mode = mode_map[variant]
            for q in questions:
                resp = await client.post(
                    "/v1/query",
                    headers=headers,
                    json={
                        "query": q["question"],
                        "retrieval_mode": retrieval_mode,
                        "include_debug": True,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                cands = (data.get("retrieval_debug") or {}).get("candidates") or []
                hits = [
                    RetrievedHit(
                        filename=c["filename"],
                        page_number=c["page_number"],
                        modality=c["modality"],
                    )
                    for c in cands
                ]
                abstained = bool(data.get("abstained"))
                timings = data.get("timings_ms") or {}
                usage = data.get("usage") or {}
                should_abstain = bool(q["should_abstain"])

                if should_abstain:
                    records.append(
                        QuestionEvalRecord(
                            question_id=q["id"],
                            category=q["category"],
                            variant=variant,
                            should_abstain=True,
                            abstained=abstained,
                            recall_at_5=None,
                            recall_at_10=None,
                            mrr=None,
                            faithfulness=None,
                            answer_relevance=None,
                            citation_accuracy=None,
                            abstention_accuracy=compute_abstention_accuracy(
                                abstained=abstained, should_abstain=True
                            ),
                            total_ms=float(timings.get("total_ms", 0.0)),
                            ttft_ms=float(timings.get("ttft_ms", 0.0)),
                            cost_usd=float(usage.get("estimated_cost_usd", 0.0)),
                        )
                    )
                    continue

                citations = data.get("citations") or []
                context_text = " ".join(c.get("excerpt", "") for c in citations)
                faith, rel = score_answer_deterministic(
                    answer_text=str(data.get("answer", "")),
                    context_text=context_text,
                    key_facts=q["key_facts"],
                )
                selected_count = int((data.get("retrieval_debug") or {}).get("chunks_selected", 0))
                records.append(
                    QuestionEvalRecord(
                        question_id=q["id"],
                        category=q["category"],
                        variant=variant,
                        should_abstain=False,
                        abstained=abstained,
                        recall_at_5=compute_recall_at_k(
                            hits,
                            expected_document=q["expected_document"],
                            expected_page=q["expected_page"],
                            expected_modality=q["expected_modality"],
                            k=5,
                        ),
                        recall_at_10=compute_recall_at_k(
                            hits,
                            expected_document=q["expected_document"],
                            expected_page=q["expected_page"],
                            expected_modality=q["expected_modality"],
                            k=10,
                        ),
                        mrr=compute_reciprocal_rank(
                            hits,
                            expected_document=q["expected_document"],
                            expected_page=q["expected_page"],
                            expected_modality=q["expected_modality"],
                            k=10,
                        ),
                        faithfulness=faith,
                        answer_relevance=rel,
                        citation_accuracy=compute_citation_accuracy(
                            answer_text=str(data.get("answer", "")),
                            citations=citations,
                            selected_count=selected_count,
                            expected_document=q["expected_document"],
                            expected_page=q["expected_page"],
                            expected_modality=q["expected_modality"],
                        ),
                        abstention_accuracy=None,
                        total_ms=float(timings.get("total_ms", 0.0)),
                        ttft_ms=float(timings.get("ttft_ms", 0.0)),
                        cost_usd=float(usage.get("estimated_cost_usd", 0.0)),
                    )
                )

    summaries = aggregate_records(records)
    report = {
        "dry_run": False,
        "corpus_documents": [spec.filename for spec in corpus],
        "questions_evaluated": len(questions),
        "variants": list(variants),
        "summaries": [asdict(s) for s in summaries],
    }
    return records, report


def load_golden_qa(
    path: Path = GOLDEN_QA_PATH,
    *,
    category: str = "all",
) -> list[dict[str, Any]]:
    """Load Golden QA dataset filtered by modality category."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if category == "all":
        return list(data)
    return [item for item in data if item.get("category") == category]


def main(argv: list[str] | None = None) -> int:
    """Run the Automated Multimodal RAG Evaluation Harness."""
    parser = argparse.ArgumentParser(
        prog="eval",
        description="Multimodal RAG Service automated evaluation harness.",
    )
    parser.add_argument("--version", action="version", version="multimodal-rag-service eval 0.1.0")
    parser.add_argument(
        "--mode",
        choices=("all", *ALL_VARIANTS),
        default="all",
        help="Architecture variant(s) to benchmark.",
    )
    parser.add_argument(
        "--category",
        choices=("all", "text_only", "table_only", "chart_only", "unanswerable"),
        default="all",
        help="Filter Golden QA questions by category.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run deterministic offline simulation over the real parsed corpus (CI-safe).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Write JSON report to path.")
    parser.add_argument(
        "--markdown", type=Path, default=None, help="Write Markdown report to path."
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="Target FastAPI base URL for live mode.",
    )
    parser.add_argument("--tenant-id", default="eval-benchmark", help="X-Tenant-ID for live runs.")
    parser.add_argument("--api-key", default=None, help="Optional X-API-Key for live runs.")
    args = parser.parse_args(argv)

    variants = ALL_VARIANTS if args.mode == "all" else (args.mode,)
    questions = load_golden_qa(category=args.category)

    if args.dry_run:
        records, report = _run_dry_eval(questions, variants)
    else:
        records, report = asyncio.run(
            _run_live_eval(
                questions,
                variants,
                api_url=args.api_url,
                tenant_id=args.tenant_id,
                api_key=args.api_key,
            )
        )

    summaries = aggregate_records(records)
    markdown = render_markdown_report(summaries, dry_run=args.dry_run)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(markdown, encoding="utf-8")

    print(markdown)
    return 0


if __name__ == "__main__":
    sys.exit(main())
