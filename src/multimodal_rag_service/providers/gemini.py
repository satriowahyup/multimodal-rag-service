"""Google Gemini LLM & Native Multimodal Embedding adapters (`google-genai>=3.5.0`)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from multimodal_rag_service.exceptions import ProviderError
from multimodal_rag_service.providers.base import (
    BaseEmbeddingProvider,
    BaseLLMProvider,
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
from multimodal_rag_service.providers.resilience import (
    RETRYABLE_STATUS_CODES,
    RetryPolicy,
    async_retry_with_backoff,
    extract_retry_after,
    extract_status_code,
    is_retryable_error,
)

# ADR-004: Disable SDK internal retries to prevent nested retry amplification.
GEMINI_HTTP_OPTIONS: dict[str, Any] = {"retry_options": {"attempts": 1}}


def create_gemini_client(
    api_key: str,
    *,
    client_factory: Callable[..., Any] = genai.Client,
) -> Any:
    """Create a `google-genai` client with internal retries explicitly disabled."""
    return client_factory(
        api_key=api_key,
        http_options={"retry_options": {"attempts": 1}},
    )


def _translate_gemini_error(exc: Exception) -> ProviderError:
    if isinstance(exc, ProviderError):
        return exc
    status_code = extract_status_code(exc)
    retry_after = extract_retry_after(exc)
    retryable = (
        status_code in RETRYABLE_STATUS_CODES
        if status_code is not None
        else is_retryable_error(exc)
    )
    return ProviderError(
        f"Gemini request failed: {exc}",
        provider="gemini",
        upstream_status_code=status_code,
        retryable=retryable,
        retry_after=retry_after,
    )


def _format_parts_for_interactions(parts: Sequence[TextPart | ImagePart]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for part in parts:
        if isinstance(part, TextPart):
            formatted.append({"type": "text", "text": part.text})
        else:
            formatted.append(
                {
                    "type": "image",
                    "data": part.to_base64(),
                    "mime_type": part.mime_type,
                }
            )
    return formatted


def _build_interactions_payload(
    messages: Sequence[MultimodalMessage],
) -> tuple[str | None, Any]:
    """Convert normalized messages into `(system_instruction, input)` for Interactions API."""
    system_segments: list[str] = []
    turns: list[MultimodalMessage] = []

    for msg in messages:
        if msg.role == "system":
            text = msg.combined_text().strip()
            if text:
                system_segments.append(text)
        else:
            turns.append(msg)

    system_instruction = "\n\n".join(system_segments) if system_segments else None

    if not turns:
        raise ValueError("At least one non-system message is required.")

    if len(turns) == 1 and turns[0].role == "user":
        return system_instruction, _format_parts_for_interactions(turns[0].parts)

    formatted_turns: list[dict[str, Any]] = []
    for msg in turns:
        role = "model" if msg.role == "assistant" else "user"
        formatted_turns.append(
            {
                "role": role,
                "content": _format_parts_for_interactions(msg.parts),
            }
        )
    return system_instruction, formatted_turns


def _extract_interaction_usage(usage_obj: Any) -> TokenUsage:
    if usage_obj is None:
        return TokenUsage()
    input_tokens = int(getattr(usage_obj, "total_input_tokens", 0) or 0)
    output_tokens = int(getattr(usage_obj, "total_output_tokens", 0) or 0)
    return TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)


def _extract_interaction_text(interaction: Any) -> str:
    output_text = getattr(interaction, "output_text", None)
    if isinstance(output_text, str):
        return output_text

    steps = getattr(interaction, "steps", None) or []
    collected: list[str] = []
    for step in steps:
        if getattr(step, "type", None) == "model_output":
            for item in getattr(step, "content", None) or []:
                if getattr(item, "type", None) == "text" and getattr(item, "text", None):
                    collected.append(str(item.text))
    return "".join(collected)


def _build_generation_config(config: GenerationConfig | None) -> dict[str, Any] | None:
    if config is None:
        return None
    gen_cfg: dict[str, Any] = {
        "temperature": config.temperature,
        "max_output_tokens": config.max_output_tokens,
    }
    return gen_cfg


class GeminiLLMProvider(BaseLLMProvider):
    """Google Gemini adapter using `google-genai>=3.5.0` async Interactions API."""

    provider_name = "gemini"
    supports_vision = True

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-4-hydrogen",
        retry_policy: RetryPolicy | None = None,
        client: Any | None = None,
        client_factory: Callable[..., Any] = genai.Client,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self.model_name = model
        self._retry_policy = retry_policy or RetryPolicy()
        self._client = (
            client
            if client is not None
            else create_gemini_client(api_key, client_factory=client_factory)
        )
        self._sleep_fn = sleep_fn

    def _build_create_kwargs(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None,
        stream: bool,
    ) -> dict[str, Any]:
        system_instruction, input_payload = _build_interactions_payload(messages)
        kwargs: dict[str, Any] = {
            "model": self.model_name,
            "input": input_payload,
            "stream": stream,
            "store": False,
        }
        if system_instruction is not None:
            kwargs["system_instruction"] = system_instruction
        gen_cfg = _build_generation_config(config)
        if gen_cfg is not None:
            kwargs["generation_config"] = gen_cfg
        if config is not None and config.response_mime_type == "application/json":
            kwargs["response_mime_type"] = "application/json"
        return kwargs

    async def generate(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        kwargs = self._build_create_kwargs(messages, config=config, stream=False)

        async def _call() -> Any:
            try:
                return await self._client.aio.interactions.create(**kwargs)
            except (genai_errors.APIError, Exception) as exc:
                raise _translate_gemini_error(exc) from exc

        retry_kwargs: dict[str, Any] = {
            "policy": self._retry_policy,
            "provider": self.provider_name,
            "operation_name": "interactions.create",
        }
        if self._sleep_fn is not None:
            retry_kwargs["sleep_fn"] = self._sleep_fn

        interaction = await async_retry_with_backoff(_call, **retry_kwargs)
        return GenerationResult(
            text=_extract_interaction_text(interaction),
            model=self.model_name,
            provider=self.provider_name,
            usage=_extract_interaction_usage(getattr(interaction, "usage", None)),
            finish_reason=getattr(interaction, "status", None),
        )

    async def stream(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> AsyncIterator[StreamChunk]:
        kwargs = self._build_create_kwargs(messages, config=config, stream=True)

        async def _open_stream() -> Any:
            try:
                return await self._client.aio.interactions.create(**kwargs)
            except (genai_errors.APIError, Exception) as exc:
                raise _translate_gemini_error(exc) from exc

        retry_kwargs: dict[str, Any] = {
            "policy": self._retry_policy,
            "provider": self.provider_name,
            "operation_name": "interactions.create.stream",
        }
        if self._sleep_fn is not None:
            retry_kwargs["sleep_fn"] = self._sleep_fn

        event_stream = await async_retry_with_backoff(_open_stream, **retry_kwargs)

        final_usage = TokenUsage()
        finish_reason: str | None = None

        try:
            async for event in event_stream:
                event_type = getattr(event, "event_type", None)
                if event_type == "step.delta":
                    delta = getattr(event, "delta", None)
                    if (
                        delta is not None
                        and getattr(delta, "type", None) == "text"
                        and getattr(delta, "text", None)
                    ):
                        yield StreamChunk(delta=str(delta.text))
                elif event_type == "interaction.completed":
                    interaction = getattr(event, "interaction", None)
                    final_usage = _extract_interaction_usage(getattr(interaction, "usage", None))
                    finish_reason = getattr(interaction, "status", "completed")
        except (genai_errors.APIError, Exception) as exc:
            raise _translate_gemini_error(exc) from exc

        yield StreamChunk(
            delta="",
            done=True,
            usage=final_usage,
            finish_reason=finish_reason or "completed",
        )


class GeminiMultimodalEmbedder(BaseEmbeddingProvider):
    """Native multimodal embedder using `gemini-embedding-2` (1536-dim MRL + L2 norm)."""

    provider_name = "gemini"
    supports_multimodal = True

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-embedding-2",
        dimensions: int = 1536,
        retry_policy: RetryPolicy | None = None,
        client: Any | None = None,
        client_factory: Callable[..., Any] = genai.Client,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self.model_name = model
        self.dimensions = dimensions
        self._retry_policy = retry_policy or RetryPolicy()
        self._client = (
            client
            if client is not None
            else create_gemini_client(api_key, client_factory=client_factory)
        )
        self._sleep_fn = sleep_fn

    async def _embed_single(
        self,
        contents: Any,
        *,
        task_type: str,
    ) -> tuple[list[float], int]:
        config = genai_types.EmbedContentConfig(
            output_dimensionality=self.dimensions,
            task_type=task_type,
        )

        async def _call() -> Any:
            try:
                return await self._client.aio.models.embed_content(
                    model=self.model_name,
                    contents=contents,
                    config=config,
                )
            except (genai_errors.APIError, Exception) as exc:
                raise _translate_gemini_error(exc) from exc

        retry_kwargs: dict[str, Any] = {
            "policy": self._retry_policy,
            "provider": self.provider_name,
            "operation_name": "models.embed_content",
        }
        if self._sleep_fn is not None:
            retry_kwargs["sleep_fn"] = self._sleep_fn

        response = await async_retry_with_backoff(_call, **retry_kwargs)
        embeddings = getattr(response, "embeddings", None) or []
        if not embeddings:
            raise ProviderError(
                "Gemini embed_content returned no embeddings.",
                provider=self.provider_name,
                retryable=False,
            )

        values = list(embeddings[0].values)
        if len(values) != self.dimensions:
            raise ProviderError(
                f"Expected {self.dimensions}-dim embedding, got {len(values)}.",
                provider=self.provider_name,
                retryable=False,
            )

        stats = getattr(embeddings[0], "statistics", None)
        token_count = int(getattr(stats, "token_count", 0) or 0)
        return l2_normalize(values), token_count

    async def embed_documents(self, items: Sequence[EmbeddingInput]) -> EmbeddingResult:
        if not items:
            return EmbeddingResult(
                vectors=[],
                model=self.model_name,
                provider=self.provider_name,
                dimensions=self.dimensions,
                usage=TokenUsage(),
            )

        vectors: list[list[float]] = []
        total_tokens = 0
        image_count = 0

        for item in items:
            if item.image_bytes is not None:
                image_part = genai_types.Part.from_bytes(
                    data=item.image_bytes,
                    mime_type=item.image_mime_type,
                )
                contents: Any = [item.text, image_part] if item.text else [image_part]
                image_count += 1
            else:
                contents = item.text

            vec, tok = await self._embed_single(contents, task_type="RETRIEVAL_DOCUMENT")
            vectors.append(vec)
            total_tokens += tok

        return EmbeddingResult(
            vectors=vectors,
            model=self.model_name,
            provider=self.provider_name,
            dimensions=self.dimensions,
            usage=TokenUsage(embedding_tokens=total_tokens, image_embeddings=image_count),
        )

    async def embed_query(self, query: str) -> EmbeddingResult:
        if not query.strip():
            raise ValueError("Query text must be non-empty.")
        vec, tok = await self._embed_single(query, task_type="RETRIEVAL_QUERY")
        return EmbeddingResult(
            vectors=[vec],
            model=self.model_name,
            provider=self.provider_name,
            dimensions=self.dimensions,
            usage=TokenUsage(embedding_tokens=tok),
        )
