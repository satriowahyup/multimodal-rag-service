"""Deterministic retrieval, grounding, citation, abstention, and judge metrics."""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from multimodal_rag_service.providers.base import (
    BaseLLMProvider,
    GenerationConfig,
    MultimodalMessage,
)

_CITATION_RE = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True, slots=True)
class RetrievedHit:
    """Minimal retrieval hit representation for deterministic metric calculation."""

    filename: str
    page_number: int | None
    modality: str
    content: str = ""


@dataclass(slots=True)
class QuestionEvalRecord:
    """Per-question evaluation outcome across retrieval, generation, and latency."""

    question_id: str
    category: str
    variant: str
    should_abstain: bool
    abstained: bool
    recall_at_5: float | None
    recall_at_10: float | None
    mrr: float | None
    faithfulness: float | None
    answer_relevance: float | None
    citation_accuracy: float | None
    abstention_accuracy: float | None
    total_ms: float
    ttft_ms: float
    cost_usd: float


@dataclass(slots=True)
class VariantSummary:
    """Aggregated metrics for one `(variant, category)` slice."""

    variant: str
    category: str
    count: int
    recall_at_5: float = 0.0
    recall_at_10: float = 0.0
    mrr: float = 0.0
    faithfulness: float = 0.0
    answer_relevance: float = 0.0
    citation_accuracy: float = 0.0
    abstention_accuracy: float | None = None
    p50_total_ms: float = 0.0
    p95_total_ms: float = 0.0
    avg_ttft_ms: float = 0.0
    avg_cost_usd: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


def _matches_ground_truth(
    hit: RetrievedHit,
    *,
    expected_document: str | None,
    expected_page: int | None,
    expected_modality: str | None,
) -> bool:
    if expected_document is None:
        return False
    return (
        hit.filename == expected_document
        and (expected_page is None or hit.page_number == expected_page)
        and (expected_modality is None or hit.modality == expected_modality)
    )


def compute_recall_at_k(
    retrieved: Sequence[RetrievedHit],
    *,
    expected_document: str | None,
    expected_page: int | None,
    expected_modality: str | None,
    k: int,
) -> float:
    """Return 1.0 if a matching ground-truth chunk appears in Top-K, else 0.0."""
    for hit in retrieved[:k]:
        if _matches_ground_truth(
            hit,
            expected_document=expected_document,
            expected_page=expected_page,
            expected_modality=expected_modality,
        ):
            return 1.0
    return 0.0


def compute_reciprocal_rank(
    retrieved: Sequence[RetrievedHit],
    *,
    expected_document: str | None,
    expected_page: int | None,
    expected_modality: str | None,
    k: int = 10,
) -> float:
    """Return `1 / rank` of the first ground-truth hit within Top-K (0.0 if absent)."""
    for rank, hit in enumerate(retrieved[:k], start=1):
        if _matches_ground_truth(
            hit,
            expected_document=expected_document,
            expected_page=expected_page,
            expected_modality=expected_modality,
        ):
            return 1.0 / float(rank)
    return 0.0


def compute_citation_accuracy(
    *,
    answer_text: str,
    citations: Sequence[dict[str, Any]],
    selected_count: int,
    expected_document: str | None,
    expected_page: int | None,
    expected_modality: str | None,
) -> float:
    """Return 1.0 iff all `[n]` in answer are valid `1..N` AND >= 1 cited source matches GT."""
    found_indices = [int(m.group(1)) for m in _CITATION_RE.finditer(answer_text)]
    if not found_indices:
        return 0.0
    if any(idx < 1 or idx > selected_count for idx in found_indices):
        return 0.0

    for cit in citations:
        if (
            cit.get("filename") == expected_document
            and (expected_page is None or cit.get("page_number") == expected_page)
            and (expected_modality is None or cit.get("modality") == expected_modality)
        ):
            return 1.0
    return 0.0


def compute_abstention_accuracy(*, abstained: bool, should_abstain: bool) -> float:
    """Return 1.0 when abstention matches expected ground truth, else 0.0."""
    return 1.0 if abstained == should_abstain else 0.0


def _normalize_fact(value: str) -> str:
    collapsed = re.sub(r"\s+", " ", value.strip().lower()).replace("percent", "%")
    return re.sub(r"\s+%", "%", collapsed)


def score_answer_deterministic(
    *,
    answer_text: str,
    context_text: str,
    key_facts: Sequence[str],
) -> tuple[float, float]:
    """Deterministic `(faithfulness, answer_relevance)` scorer for offline `--dry-run` CI."""
    if not key_facts:
        return 1.0, 1.0

    norm_answer = _normalize_fact(answer_text)
    norm_context = _normalize_fact(context_text)

    matched_facts = sum(1 for f in key_facts if _normalize_fact(f) in norm_answer)
    relevance = matched_facts / float(len(key_facts))

    # Faithfulness checks whether key facts cited in the answer appear in retrieved context
    supported = sum(
        1
        for f in key_facts
        if _normalize_fact(f) in norm_answer and _normalize_fact(f) in norm_context
    )
    mentioned = max(1, matched_facts)
    faithfulness = supported / float(mentioned) if matched_facts > 0 else 0.0
    return round(faithfulness, 4), round(relevance, 4)


async def judge_answer_with_llm(
    judge_llm: BaseLLMProvider,
    *,
    question: str,
    answer: str,
    expected_answer: str,
    context_text: str,
    key_facts: Sequence[str],
) -> tuple[float, float]:
    """LLM-as-a-Judge rubric scoring `(faithfulness, answer_relevance)` on `[0.0, 1.0]`."""
    prompt = (
        f"Question: {question}\n"
        f"Expected Answer: {expected_answer}\n"
        f"Key Facts: {', '.join(key_facts)}\n"
        f"Retrieved Context:\n{context_text[:3000]}\n\n"
        f"Model Answer:\n{answer}\n\n"
        'Return ONLY JSON: {"faithfulness": 0.0..1.0, "answer_relevance": 0.0..1.0}.'
    )
    res = await judge_llm.generate(
        [
            MultimodalMessage.text(
                "system",
                "You are a strict factual RAG evaluation judge. Score faithfulness (supported by "
                "context without hallucination) and answer_relevance (matches expected answer and "
                "key facts, tolerating equivalent numeric formatting).",
            ),
            MultimodalMessage.text("user", prompt),
        ],
        config=GenerationConfig(
            temperature=0.0,
            max_output_tokens=256,
            response_mime_type="application/json",
        ),
    )
    try:
        parsed = json.loads(res.text.strip())
        faith = max(0.0, min(1.0, float(parsed["faithfulness"])))
        rel = max(0.0, min(1.0, float(parsed["answer_relevance"])))
        return round(faith, 4), round(rel, 4)
    except Exception:
        return score_answer_deterministic(
            answer_text=answer,
            context_text=context_text,
            key_facts=key_facts,
        )


def _mean(values: Sequence[float | None]) -> float:
    clean = [v for v in values if v is not None]
    if not clean:
        return 0.0
    return round(sum(clean) / float(len(clean)), 4)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def aggregate_records(records: Sequence[QuestionEvalRecord]) -> list[VariantSummary]:
    """Aggregate per-question results into overall and per-category summaries per variant."""
    by_variant: dict[str, list[QuestionEvalRecord]] = defaultdict(list)
    for rec in records:
        by_variant[rec.variant].append(rec)

    summaries: list[VariantSummary] = []
    for variant, items in by_variant.items():
        answerable = [r for r in items if not r.should_abstain]
        negatives = [r for r in items if r.should_abstain]

        summaries.append(
            VariantSummary(
                variant=variant,
                category="overall",
                count=len(items),
                recall_at_5=_mean([r.recall_at_5 for r in answerable]),
                recall_at_10=_mean([r.recall_at_10 for r in answerable]),
                mrr=_mean([r.mrr for r in answerable]),
                faithfulness=_mean([r.faithfulness for r in answerable]),
                answer_relevance=_mean([r.answer_relevance for r in answerable]),
                citation_accuracy=_mean([r.citation_accuracy for r in answerable]),
                abstention_accuracy=_mean([r.abstention_accuracy for r in negatives])
                if negatives
                else None,
                p50_total_ms=_percentile([r.total_ms for r in items], 50.0),
                p95_total_ms=_percentile([r.total_ms for r in items], 95.0),
                avg_ttft_ms=round(_mean([r.ttft_ms for r in items]), 2),
                avg_cost_usd=round(_mean([r.cost_usd for r in items]), 6),
            )
        )

        for cat in ("text_only", "table_only", "chart_only", "unanswerable"):
            cat_items = [r for r in items if r.category == cat]
            if not cat_items:
                continue
            summaries.append(
                VariantSummary(
                    variant=variant,
                    category=cat,
                    count=len(cat_items),
                    recall_at_5=_mean([r.recall_at_5 for r in cat_items]),
                    recall_at_10=_mean([r.recall_at_10 for r in cat_items]),
                    mrr=_mean([r.mrr for r in cat_items]),
                    faithfulness=_mean([r.faithfulness for r in cat_items]),
                    answer_relevance=_mean([r.answer_relevance for r in cat_items]),
                    citation_accuracy=_mean([r.citation_accuracy for r in cat_items]),
                    abstention_accuracy=_mean([r.abstention_accuracy for r in cat_items])
                    if cat == "unanswerable"
                    else None,
                    p50_total_ms=_percentile([r.total_ms for r in cat_items], 50.0),
                    p95_total_ms=_percentile([r.total_ms for r in cat_items], 95.0),
                    avg_ttft_ms=round(_mean([r.ttft_ms for r in cat_items]), 2),
                    avg_cost_usd=round(_mean([r.cost_usd for r in cat_items]), 6),
                )
            )

    return summaries


def render_markdown_report(
    summaries: Sequence[VariantSummary],
    *,
    dry_run: bool = False,
) -> str:
    """Format comparative benchmark summaries as a Markdown report ready for README.md."""
    mode_label = (
        "Deterministic Dry-Run Simulation (Zero External API Calls)"
        if dry_run
        else "Live Multimodal RAG Benchmark"
    )
    lines = [
        f"# Multimodal RAG Evaluation Report ({mode_label})",
        "",
        "## Overall Architecture Comparison",
        "",
        "| System Variant | Category | Recall@5 | MRR | Faithfulness | Answer Relevance | "
        "Citation Acc | Abstention Acc | p95 Latency (ms) | Avg Cost ($) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        if s.category != "overall":
            continue
        abs_str = f"{s.abstention_accuracy:.3f}" if s.abstention_accuracy is not None else "N/A"
        lines.append(
            f"| `{s.variant}` | {s.category} | {s.recall_at_5:.3f} | {s.mrr:.3f} | "
            f"{s.faithfulness:.3f} | {s.answer_relevance:.3f} | {s.citation_accuracy:.3f} | "
            f"{abs_str} | {s.p95_total_ms:.1f} | ${s.avg_cost_usd:.5f} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by Modality",
            "",
            "| System Variant | Category | Count | Recall@5 | MRR | Faithfulness | "
            "Answer Relevance | Citation Acc | Abstention Acc |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for s in summaries:
        if s.category == "overall":
            continue
        abs_str = f"{s.abstention_accuracy:.3f}" if s.abstention_accuracy is not None else "-"
        lines.append(
            f"| `{s.variant}` | {s.category} | {s.count} | {s.recall_at_5:.3f} | {s.mrr:.3f} | "
            f"{s.faithfulness:.3f} | {s.answer_relevance:.3f} | {s.citation_accuracy:.3f} | "
            f"{abs_str} |"
        )
    lines.append("")
    return "\n".join(lines)
