"""Multi-provider LLM & multimodal embedding gateway package."""

from multimodal_rag_service.providers.anthropic import AnthropicLLMProvider
from multimodal_rag_service.providers.base import (
    BaseEmbeddingProvider,
    BaseLLMProvider,
    ContentPart,
    EmbeddingInput,
    EmbeddingResult,
    GenerationConfig,
    GenerationResult,
    ImagePart,
    MultimodalMessage,
    StreamChunk,
    TextPart,
    TokenUsage,
    l2_normalize,
)
from multimodal_rag_service.providers.factory import (
    create_embedding_provider,
    create_llm_provider,
)
from multimodal_rag_service.providers.gemini import (
    GEMINI_HTTP_OPTIONS,
    GeminiLLMProvider,
    GeminiMultimodalEmbedder,
    create_gemini_client,
)
from multimodal_rag_service.providers.openai_compat import (
    OpenAICompatibleEmbedder,
    OpenAICompatibleLLMProvider,
)
from multimodal_rag_service.providers.pricing import (
    DEFAULT_MODEL_PRICING,
    ModelPricing,
    estimate_embedding_cost_usd,
    estimate_generation_cost_usd,
    estimate_total_cost_usd,
    resolve_model_pricing,
)
from multimodal_rag_service.providers.resilience import (
    NON_RETRYABLE_STATUS_CODES,
    RETRYABLE_STATUS_CODES,
    RetryPolicy,
    async_retry_with_backoff,
)

__all__ = [
    "DEFAULT_MODEL_PRICING",
    "GEMINI_HTTP_OPTIONS",
    "NON_RETRYABLE_STATUS_CODES",
    "RETRYABLE_STATUS_CODES",
    "AnthropicLLMProvider",
    "BaseEmbeddingProvider",
    "BaseLLMProvider",
    "ContentPart",
    "EmbeddingInput",
    "EmbeddingResult",
    "GeminiLLMProvider",
    "GeminiMultimodalEmbedder",
    "GenerationConfig",
    "GenerationResult",
    "ImagePart",
    "ModelPricing",
    "MultimodalMessage",
    "OpenAICompatibleEmbedder",
    "OpenAICompatibleLLMProvider",
    "RetryPolicy",
    "StreamChunk",
    "TextPart",
    "TokenUsage",
    "async_retry_with_backoff",
    "create_embedding_provider",
    "create_gemini_client",
    "create_llm_provider",
    "estimate_embedding_cost_usd",
    "estimate_generation_cost_usd",
    "estimate_total_cost_usd",
    "l2_normalize",
    "resolve_model_pricing",
]
