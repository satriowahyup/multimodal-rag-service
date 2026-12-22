"""OpenAI-compatible LLM & text-embedding fallback adapters (OpenAI/DeepSeek/Groq/Ollama)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import httpx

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
    parse_retry_after,
)


def _openai_headers(api_key: str | None) -> dict[str, str]:
    headers = {"content-type": "application/json"}
    if api_key and api_key.strip():
        headers["authorization"] = f"Bearer {api_key.strip()}"
    return headers


def _openai_http_error(response: httpx.Response, body_text: str) -> ProviderError:
    status_code = response.status_code
    retry_after = parse_retry_after(response.headers.get("retry-after"))
    return ProviderError(
        f"OpenAI-compatible API error (HTTP {status_code}): {body_text[:400]}",
        provider="openai_compatible",
        upstream_status_code=status_code,
        retryable=status_code in RETRYABLE_STATUS_CODES,
        retry_after=retry_after,
    )


def _format_openai_messages(
    messages: Sequence[MultimodalMessage],
    *,
    supports_vision: bool,
) -> list[dict[str, Any]]:
    if not messages:
        raise ValueError("At least one message is required.")

    wire_messages: list[dict[str, Any]] = []
    for msg in messages:
        has_images = any(isinstance(part, ImagePart) for part in msg.parts)
        if not has_images:
            wire_messages.append({"role": msg.role, "content": msg.combined_text()})
            continue

        if not supports_vision:
            text_segments = [part.text for part in msg.parts if isinstance(part, TextPart)]
            image_count = sum(1 for part in msg.parts if isinstance(part, ImagePart))
            text_segments.append(
                f"[{image_count} visual attachment(s) omitted: model does not support vision]"
            )
            wire_messages.append({"role": msg.role, "content": "\n".join(text_segments)})
            continue

        content_blocks: list[dict[str, Any]] = []
        for part in msg.parts:
            if isinstance(part, TextPart):
                content_blocks.append({"type": "text", "text": part.text})
            elif isinstance(part, ImagePart):
                content_blocks.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": part.to_data_url()},
                    }
                )
        wire_messages.append({"role": msg.role, "content": content_blocks})
    return wire_messages


class OpenAICompatibleLLMProvider(BaseLLMProvider):
    """OpenAI / DeepSeek / Groq / Ollama `/chat/completions` adapter."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        supports_vision: bool = True,
        timeout_seconds: float = 60.0,
        retry_policy: RetryPolicy | None = None,
        http_client: httpx.AsyncClient | None = None,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self.model_name = model
        self.supports_vision = supports_vision
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._retry_policy = retry_policy or RetryPolicy()
        self._sleep_fn = sleep_fn
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout_seconds),
        )

    def _endpoint_url(self) -> str:
        return f"{self._base_url}/chat/completions"

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _build_payload(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None,
        stream: bool,
    ) -> dict[str, Any]:
        effective_cfg = config or GenerationConfig()
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": _format_openai_messages(messages, supports_vision=self.supports_vision),
            "temperature": effective_cfg.temperature,
            "max_tokens": effective_cfg.max_output_tokens,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if effective_cfg.response_mime_type == "application/json":
            payload["response_format"] = {"type": "json_object"}
        return payload

    async def generate(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        payload = self._build_payload(messages, config=config, stream=False)

        async def _call() -> dict[str, Any]:
            response = await self._client.post(
                self._endpoint_url(),
                headers=_openai_headers(self._api_key),
                json=payload,
            )
            if response.status_code >= 400:
                raise _openai_http_error(response, response.text)
            return dict(response.json())

        retry_kwargs: dict[str, Any] = {
            "policy": self._retry_policy,
            "provider": self.provider_name,
            "operation_name": "chat.completions.create",
        }
        if self._sleep_fn is not None:
            retry_kwargs["sleep_fn"] = self._sleep_fn

        data = await async_retry_with_backoff(_call, **retry_kwargs)
        choices = data.get("choices") or []
        if not choices:
            raise ProviderError(
                "OpenAI-compatible response contained no choices.",
                provider=self.provider_name,
                retryable=False,
            )

        message_obj = choices[0].get("message") or {}
        content = message_obj.get("content") or ""
        usage_raw = data.get("usage") or {}
        usage = TokenUsage(
            input_tokens=int(usage_raw.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage_raw.get("completion_tokens", 0) or 0),
        )
        return GenerationResult(
            text=str(content),
            model=str(data.get("model") or self.model_name),
            provider=self.provider_name,
            usage=usage,
            finish_reason=choices[0].get("finish_reason"),
        )

    async def stream(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> AsyncIterator[StreamChunk]:
        payload = self._build_payload(messages, config=config, stream=True)

        async def _open_stream() -> httpx.Response:
            request = self._client.build_request(
                "POST",
                self._endpoint_url(),
                headers=_openai_headers(self._api_key),
                json=payload,
            )
            response = await self._client.send(request, stream=True)
            if response.status_code >= 400:
                body = (await response.aread()).decode("utf-8", errors="replace")
                await response.aclose()
                raise _openai_http_error(response, body)
            return response

        retry_kwargs: dict[str, Any] = {
            "policy": self._retry_policy,
            "provider": self.provider_name,
            "operation_name": "chat.completions.stream",
        }
        if self._sleep_fn is not None:
            retry_kwargs["sleep_fn"] = self._sleep_fn

        response = await async_retry_with_backoff(_open_stream, **retry_kwargs)

        input_tokens = 0
        output_tokens = 0
        finish_reason: str | None = None

        try:
            async for raw_line in response.aiter_lines():
                line = raw_line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line.removeprefix("data:").strip()
                if data_str == "[DONE]":
                    break

                event = json.loads(data_str)
                usage_raw = event.get("usage")
                if isinstance(usage_raw, dict):
                    input_tokens = int(usage_raw.get("prompt_tokens", input_tokens) or 0)
                    output_tokens = int(usage_raw.get("completion_tokens", output_tokens) or 0)

                choices = event.get("choices") or []
                if choices:
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = str(choice["finish_reason"])
                    delta = choice.get("delta") or {}
                    text_delta = delta.get("content")
                    if text_delta:
                        yield StreamChunk(delta=str(text_delta))
        finally:
            await response.aclose()

        yield StreamChunk(
            delta="",
            done=True,
            usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
            finish_reason=finish_reason or "stop",
        )


class OpenAICompatibleEmbedder(BaseEmbeddingProvider):
    """Fallback 1536-dim L2-normalized text embedder over `/embeddings`."""

    provider_name = "openai_compatible"
    supports_multimodal = False

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        send_dimensions: bool = True,
        timeout_seconds: float = 60.0,
        retry_policy: RetryPolicy | None = None,
        http_client: httpx.AsyncClient | None = None,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self.model_name = model
        self.dimensions = dimensions
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._send_dimensions = send_dimensions
        self._retry_policy = retry_policy or RetryPolicy()
        self._sleep_fn = sleep_fn
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout_seconds),
        )

    def _endpoint_url(self) -> str:
        return f"{self._base_url}/embeddings"

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _embed_texts(self, texts: Sequence[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(
                vectors=[],
                model=self.model_name,
                provider=self.provider_name,
                dimensions=self.dimensions,
                usage=TokenUsage(),
            )

        payload: dict[str, Any] = {
            "model": self.model_name,
            "input": list(texts),
        }
        if self._send_dimensions:
            payload["dimensions"] = self.dimensions

        async def _call() -> dict[str, Any]:
            response = await self._client.post(
                self._endpoint_url(),
                headers=_openai_headers(self._api_key),
                json=payload,
            )
            if response.status_code >= 400:
                raise _openai_http_error(response, response.text)
            return dict(response.json())

        retry_kwargs: dict[str, Any] = {
            "policy": self._retry_policy,
            "provider": self.provider_name,
            "operation_name": "embeddings.create",
        }
        if self._sleep_fn is not None:
            retry_kwargs["sleep_fn"] = self._sleep_fn

        data = await async_retry_with_backoff(_call, **retry_kwargs)
        items = sorted(data.get("data") or [], key=lambda entry: int(entry.get("index", 0)))
        if len(items) != len(texts):
            raise ProviderError(
                f"Expected {len(texts)} embeddings, received {len(items)}.",
                provider=self.provider_name,
                retryable=False,
            )

        vectors: list[list[float]] = []
        for entry in items:
            raw_vec = list(entry.get("embedding") or [])
            if len(raw_vec) != self.dimensions:
                raise ProviderError(
                    f"Expected {self.dimensions}-dim embedding, received {len(raw_vec)}.",
                    provider=self.provider_name,
                    retryable=False,
                )
            vectors.append(l2_normalize(raw_vec))

        usage_raw = data.get("usage") or {}
        emb_tokens = int(usage_raw.get("prompt_tokens", usage_raw.get("total_tokens", 0)) or 0)
        return EmbeddingResult(
            vectors=vectors,
            model=str(data.get("model") or self.model_name),
            provider=self.provider_name,
            dimensions=self.dimensions,
            usage=TokenUsage(embedding_tokens=emb_tokens),
        )

    async def embed_documents(self, items: Sequence[EmbeddingInput]) -> EmbeddingResult:
        texts: list[str] = []
        for item in items:
            if not item.text or not item.text.strip():
                raise ValueError(
                    "OpenAICompatibleEmbedder is text-only and requires non-empty text "
                    "(use structured VLM caption text for chart chunks)."
                )
            texts.append(item.text)
        return await self._embed_texts(texts)

    async def embed_query(self, query: str) -> EmbeddingResult:
        if not query.strip():
            raise ValueError("Query text must be non-empty.")
        return await self._embed_texts([query])
