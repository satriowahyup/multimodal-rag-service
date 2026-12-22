"""USD cost estimation for multimodal embeddings and LLM generation tokens."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Pricing rates in USD per 1M tokens (and per image for multimodal embeddings)."""

    input_per_million_usd: float = 0.0
    output_per_million_usd: float = 0.0
    embedding_per_million_usd: float = 0.0
    image_embedding_usd: float = 0.0


ZERO_PRICING = ModelPricing()

DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    # Google Gemini generation & VLM models
    "gemini-4-hydrogen": ModelPricing(input_per_million_usd=1.50, output_per_million_usd=7.50),
    "gemini-4-neon": ModelPricing(input_per_million_usd=2.50, output_per_million_usd=12.50),
    "gemini-4-argon": ModelPricing(input_per_million_usd=1.25, output_per_million_usd=6.25),
    "gemini-4-carbon": ModelPricing(input_per_million_usd=5.00, output_per_million_usd=25.00),
    "gemini-3.5-flash-lite": ModelPricing(input_per_million_usd=0.10, output_per_million_usd=0.40),
    # Google Gemini embeddings
    "gemini-embedding-2": ModelPricing(
        embedding_per_million_usd=0.20,
        image_embedding_usd=0.00012,
    ),
    "gemini-embedding-001": ModelPricing(embedding_per_million_usd=0.15),
    # Anthropic Claude
    "claude-sonnet-4-6": ModelPricing(input_per_million_usd=3.00, output_per_million_usd=15.00),
    "claude-haiku-4-5": ModelPricing(input_per_million_usd=0.80, output_per_million_usd=4.00),
    # OpenAI & OpenAI-compatible
    "gpt-4o-mini": ModelPricing(input_per_million_usd=0.15, output_per_million_usd=0.60),
    "gpt-4o": ModelPricing(input_per_million_usd=2.50, output_per_million_usd=10.00),
    "text-embedding-3-small": ModelPricing(embedding_per_million_usd=0.02),
    "text-embedding-3-large": ModelPricing(embedding_per_million_usd=0.13),
}


def resolve_model_pricing(
    model: str,
    *,
    overrides: Mapping[str, ModelPricing] | None = None,
) -> ModelPricing:
    """Resolve pricing for a model name with local `ollama/*` and prefix fallback."""
    normalized = model.strip().lower()
    if normalized.startswith("models/"):
        normalized = normalized.removeprefix("models/")

    if overrides:
        for key, pricing in overrides.items():
            if key.strip().lower() == normalized:
                return pricing

    if normalized.startswith("ollama/"):
        return ZERO_PRICING

    if normalized in DEFAULT_MODEL_PRICING:
        return DEFAULT_MODEL_PRICING[normalized]

    # Prefix match for versioned snapshots (e.g., `claude-sonnet-4-6-20260501`).
    for key, pricing in DEFAULT_MODEL_PRICING.items():
        if normalized.startswith(f"{key}-"):
            return pricing

    return ZERO_PRICING


def estimate_generation_cost_usd(
    model: str,
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    overrides: Mapping[str, ModelPricing] | None = None,
) -> float:
    """Estimate USD cost for LLM generation tokens."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts must be non-negative.")
    pricing = resolve_model_pricing(model, overrides=overrides)
    cost = (input_tokens / 1_000_000.0) * pricing.input_per_million_usd + (
        output_tokens / 1_000_000.0
    ) * pricing.output_per_million_usd
    return round(cost, 8)


def estimate_embedding_cost_usd(
    model: str,
    *,
    embedding_tokens: int = 0,
    image_count: int = 0,
    overrides: Mapping[str, ModelPricing] | None = None,
) -> float:
    """Estimate USD cost for text and multimodal image embeddings."""
    if embedding_tokens < 0 or image_count < 0:
        raise ValueError("embedding_tokens and image_count must be non-negative.")
    pricing = resolve_model_pricing(model, overrides=overrides)
    cost = (embedding_tokens / 1_000_000.0) * pricing.embedding_per_million_usd + (
        image_count * pricing.image_embedding_usd
    )
    return round(cost, 8)


def estimate_total_cost_usd(
    *,
    generation_model: str | None = None,
    embedding_model: str | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    embedding_tokens: int = 0,
    image_embeddings: int = 0,
    overrides: Mapping[str, ModelPricing] | None = None,
) -> float:
    """Estimate combined embedding + generation USD cost for a request."""
    total = 0.0
    if embedding_model:
        total += estimate_embedding_cost_usd(
            embedding_model,
            embedding_tokens=embedding_tokens,
            image_count=image_embeddings,
            overrides=overrides,
        )
    if generation_model:
        total += estimate_generation_cost_usd(
            generation_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            overrides=overrides,
        )
    return round(total, 8)
