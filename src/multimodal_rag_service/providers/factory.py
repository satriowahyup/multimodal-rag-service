"""Factory and configuration validator for LLM and embedding providers."""

from __future__ import annotations

from urllib.parse import urlparse

from multimodal_rag_service.config import Settings
from multimodal_rag_service.exceptions import ProviderConfigurationError
from multimodal_rag_service.providers.anthropic import AnthropicLLMProvider
from multimodal_rag_service.providers.base import BaseEmbeddingProvider, BaseLLMProvider
from multimodal_rag_service.providers.gemini import (
    GeminiLLMProvider,
    GeminiMultimodalEmbedder,
)
from multimodal_rag_service.providers.openai_compat import (
    OpenAICompatibleEmbedder,
    OpenAICompatibleLLMProvider,
)
from multimodal_rag_service.providers.resilience import RetryPolicy

SUPPORTED_LLM_PROVIDERS: frozenset[str] = frozenset({"gemini", "anthropic", "openai_compatible"})
SUPPORTED_EMBEDDING_PROVIDERS: frozenset[str] = frozenset({"gemini", "openai_compatible"})


def _retry_policy_from_settings(settings: Settings) -> RetryPolicy:
    return RetryPolicy(
        max_attempts=settings.llm_retry_max_attempts,
        base_delay_seconds=settings.llm_retry_base_delay_seconds,
        max_delay_seconds=settings.llm_retry_max_delay_seconds,
    )


def _is_local_endpoint(base_url: str) -> bool:
    host = (urlparse(base_url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "0.0.0.0", "host.docker.internal", "ollama"}


def create_llm_provider(
    settings: Settings,
    *,
    provider: str | None = None,
    model: str | None = None,
) -> BaseLLMProvider:
    """Instantiate and validate an LLM provider adapter for the requested protocol."""
    selected_provider = (provider or settings.llm_provider).strip().lower()
    selected_model = (model or settings.llm_model).strip()
    if not selected_model:
        raise ProviderConfigurationError(
            "LLM model name must be non-empty.",
            provider=selected_provider,
        )

    retry_policy = _retry_policy_from_settings(settings)

    if selected_provider == "gemini":
        if settings.gemini_api_key is None:
            raise ProviderConfigurationError(
                "GEMINI_API_KEY is required when using the 'gemini' LLM provider.",
                provider="gemini",
            )
        return GeminiLLMProvider(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=selected_model,
            retry_policy=retry_policy,
        )

    if selected_provider == "anthropic":
        if settings.anthropic_api_key is None:
            raise ProviderConfigurationError(
                "ANTHROPIC_API_KEY is required when using the 'anthropic' LLM provider.",
                provider="anthropic",
            )
        return AnthropicLLMProvider(
            api_key=settings.anthropic_api_key.get_secret_value(),
            model=selected_model,
            base_url=settings.anthropic_base_url,
            timeout_seconds=settings.llm_timeout_seconds,
            retry_policy=retry_policy,
        )

    if selected_provider == "openai_compatible":
        api_key = (
            settings.openai_api_key.get_secret_value()
            if settings.openai_api_key is not None
            else None
        )
        if not api_key and not _is_local_endpoint(settings.openai_base_url):
            raise ProviderConfigurationError(
                "OPENAI_API_KEY is required for non-local OpenAI-compatible endpoints.",
                provider="openai_compatible",
            )
        return OpenAICompatibleLLMProvider(
            model=selected_model,
            base_url=settings.openai_base_url,
            api_key=api_key,
            supports_vision=settings.openai_compat_supports_vision,
            timeout_seconds=settings.llm_timeout_seconds,
            retry_policy=retry_policy,
        )

    raise ProviderConfigurationError(
        f"Unsupported LLM provider {selected_provider!r}. "
        f"Expected one of: {sorted(SUPPORTED_LLM_PROVIDERS)}.",
        provider=selected_provider,
    )


def create_embedding_provider(
    settings: Settings,
    *,
    provider: str | None = None,
    model: str | None = None,
) -> BaseEmbeddingProvider:
    """Instantiate and validate an embedding provider (Gemini multimodal or OpenAI fallback)."""
    selected_provider = (provider or settings.embedding_provider).strip().lower()
    selected_model = (model or settings.embedding_model).strip()
    if not selected_model:
        raise ProviderConfigurationError(
            "Embedding model name must be non-empty.",
            provider=selected_provider,
        )

    retry_policy = _retry_policy_from_settings(settings)

    if selected_provider == "gemini":
        if settings.gemini_api_key is None:
            raise ProviderConfigurationError(
                "GEMINI_API_KEY is required when using the 'gemini' embedding provider.",
                provider="gemini",
            )
        return GeminiMultimodalEmbedder(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=selected_model,
            dimensions=settings.embedding_dimensions,
            retry_policy=retry_policy,
        )

    if selected_provider == "openai_compatible":
        api_key = (
            settings.openai_api_key.get_secret_value()
            if settings.openai_api_key is not None
            else None
        )
        if not api_key and not _is_local_endpoint(settings.openai_base_url):
            raise ProviderConfigurationError(
                "OPENAI_API_KEY is required for non-local OpenAI-compatible embedding endpoints.",
                provider="openai_compatible",
            )
        return OpenAICompatibleEmbedder(
            model=selected_model,
            dimensions=settings.embedding_dimensions,
            base_url=settings.openai_base_url,
            api_key=api_key,
            timeout_seconds=settings.llm_timeout_seconds,
            retry_policy=retry_policy,
        )

    raise ProviderConfigurationError(
        f"Unsupported embedding provider {selected_provider!r}. "
        f"Expected one of: {sorted(SUPPORTED_EMBEDDING_PROVIDERS)}.",
        provider=selected_provider,
    )
