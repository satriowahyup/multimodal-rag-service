"""Unit tests for USD pricing and cost accounting across models and modalities."""

from __future__ import annotations

import pytest

from multimodal_rag_service.providers.pricing import (
    ModelPricing,
    estimate_embedding_cost_usd,
    estimate_generation_cost_usd,
    estimate_total_cost_usd,
    resolve_model_pricing,
)


def test_generation_cost_calculation_matches_spec_rates() -> None:
    # gemini-4-hydrogen: $1.50 / 1M in, $7.50 / 1M out
    cost = estimate_generation_cost_usd(
        "gemini-4-hydrogen",
        input_tokens=1_000_000,
        output_tokens=200_000,
    )
    assert cost == pytest.approx(3.0)

    # claude-sonnet-4-6: $3.00 / 1M in, $15.00 / 1M out
    claude_cost = estimate_generation_cost_usd(
        "claude-sonnet-4-6",
        input_tokens=100_000,
        output_tokens=10_000,
    )
    assert claude_cost == pytest.approx(0.45)

    # Versioned snapshot prefix resolution
    snapshot_pricing = resolve_model_pricing("claude-sonnet-4-6-20260501")
    assert snapshot_pricing.input_per_million_usd == 3.00


def test_multimodal_embedding_cost_includes_text_and_images() -> None:
    # gemini-embedding-2: $0.20 / 1M text tokens + $0.00012 per image
    cost = estimate_embedding_cost_usd(
        "gemini-embedding-2",
        embedding_tokens=500_000,
        image_count=10,
    )
    assert cost == pytest.approx(0.10 + 0.0012)

    # text-embedding-3-small: $0.02 / 1M tokens
    fallback_cost = estimate_embedding_cost_usd(
        "text-embedding-3-small",
        embedding_tokens=1_000_000,
    )
    assert fallback_cost == pytest.approx(0.02)


def test_combined_cost_and_ollama_zero_pricing() -> None:
    total = estimate_total_cost_usd(
        generation_model="gemini-3.5-flash-lite",
        embedding_model="gemini-embedding-2",
        input_tokens=10_000,
        output_tokens=2_000,
        embedding_tokens=5_000,
        image_embeddings=2,
    )
    expected = (
        (5_000 / 1_000_000) * 0.20
        + 2 * 0.00012
        + (10_000 / 1_000_000) * 0.10
        + (2_000 / 1_000_000) * 0.40
    )
    assert total == pytest.approx(expected)

    assert (
        estimate_generation_cost_usd("ollama/qwen2.5:14b", input_tokens=50_000, output_tokens=5_000)
        == 0.0
    )
    assert resolve_model_pricing("unknown-model-x").input_per_million_usd == 0.0


def test_custom_pricing_overrides_and_negative_guard() -> None:
    custom = {"custom-vlm": ModelPricing(input_per_million_usd=2.0, output_per_million_usd=4.0)}
    cost = estimate_generation_cost_usd(
        "custom-vlm",
        input_tokens=500_000,
        output_tokens=250_000,
        overrides=custom,
    )
    assert cost == pytest.approx(2.0)

    with pytest.raises(ValueError, match="non-negative"):
        estimate_generation_cost_usd("gemini-4-hydrogen", input_tokens=-1)
    with pytest.raises(ValueError, match="non-negative"):
        estimate_embedding_cost_usd("gemini-embedding-2", image_count=-1)
