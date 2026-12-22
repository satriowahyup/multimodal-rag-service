"""Unit tests for Phase 5 Evaluation Harness metrics, Golden QA dataset, and `--dry-run` CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from eval.datasets.build_corpus import build_benchmark_corpus
from eval.metrics import (
    RetrievedHit,
    compute_abstention_accuracy,
    compute_citation_accuracy,
    compute_recall_at_k,
    compute_reciprocal_rank,
    score_answer_deterministic,
)
from eval.runner import load_golden_qa
from eval.runner import main as eval_main


def test_retrieval_citation_and_abstention_metric_math() -> None:
    hits = [
        RetrievedHit(filename="a.pdf", page_number=1, modality="text"),
        RetrievedHit(filename="b.pdf", page_number=3, modality="chart"),
        RetrievedHit(filename="c.pdf", page_number=2, modality="table"),
    ]

    assert (
        compute_recall_at_k(
            hits, expected_document="b.pdf", expected_page=3, expected_modality="chart", k=5
        )
        == 1.0
    )
    assert (
        compute_recall_at_k(
            hits, expected_document="b.pdf", expected_page=3, expected_modality="chart", k=1
        )
        == 0.0
    )
    assert compute_reciprocal_rank(
        hits, expected_document="b.pdf", expected_page=3, expected_modality="chart", k=5
    ) == pytest.approx(0.5)

    # Valid citation referencing GT
    assert (
        compute_citation_accuracy(
            answer_text="APAC Q3 margin is 24.8% [2].",
            citations=[{"filename": "b.pdf", "page_number": 3, "modality": "chart"}],
            selected_count=3,
            expected_document="b.pdf",
            expected_page=3,
            expected_modality="chart",
        )
        == 1.0
    )
    # Out-of-range hallucinated citation [9] fails accuracy
    assert (
        compute_citation_accuracy(
            answer_text="APAC Q3 margin is 24.8% [2][9].",
            citations=[{"filename": "b.pdf", "page_number": 3, "modality": "chart"}],
            selected_count=3,
            expected_document="b.pdf",
            expected_page=3,
            expected_modality="chart",
        )
        == 0.0
    )

    assert compute_abstention_accuracy(abstained=True, should_abstain=True) == 1.0
    assert compute_abstention_accuracy(abstained=False, should_abstain=True) == 0.0

    faith, rel = score_answer_deterministic(
        answer_text="Margin reached 24.8 percent in Q3.",
        context_text="APAC Operating Margin: Q3=24.8%.",
        key_facts=["24.8%", "Q3"],
    )
    assert faith == 1.0
    assert rel == 1.0


def test_golden_qa_dataset_is_balanced_across_modalities() -> None:
    qa = load_golden_qa()
    assert len(qa) == 35
    counts: dict[str, int] = {}
    for item in qa:
        counts[item["category"]] = counts.get(item["category"], 0) + 1
    assert counts == {
        "text_only": 10,
        "table_only": 10,
        "chart_only": 10,
        "unanswerable": 5,
    }


def test_benchmark_corpus_and_eval_cli_dry_run(tmp_path: Path) -> None:
    corpus = build_benchmark_corpus()
    assert len(corpus) == 3
    assert all(spec.pdf_bytes.startswith(b"%PDF") for spec in corpus)

    json_out = tmp_path / "latest.json"
    md_out = tmp_path / "latest.md"
    exit_code = eval_main(
        ["--dry-run", "--mode", "all", "--output", str(json_out), "--markdown", str(md_out)]
    )
    assert exit_code == 0
    assert json_out.exists()
    assert md_out.exists()

    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["dry_run"] is True
    assert report["questions_evaluated"] == 35
    overall = {s["variant"]: s for s in report["summaries"] if s["category"] == "overall"}
    assert set(overall.keys()) == {"vector_only", "hybrid_rrf", "multimodal_hybrid_rerank"}
    # Multimodal Hybrid + Reranker must outperform Vector-Only on overall Recall@5 & MRR
    assert (
        overall["multimodal_hybrid_rerank"]["recall_at_5"] >= overall["vector_only"]["recall_at_5"]
    )
    assert overall["multimodal_hybrid_rerank"]["mrr"] >= overall["vector_only"]["mrr"]
