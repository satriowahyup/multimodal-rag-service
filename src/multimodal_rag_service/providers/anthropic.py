"""Anthropic Messages API adapter over `httpx.AsyncClient` with HTTP 529 retry."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

import httpx

from multimodal_rag_service.exceptions import ProviderError
from multimodal_rag_service.providers.base import (
    BaseLLMProvider,
    GenerationConfig,
    GenerationResult,
    ImagePart,
    MultimodalMessage,
    StreamChunk,
    TextPart,
    TokenUsage,
)
from multimodal_rag_service.providers.resilience import (
    RETRYABLE_STATUS_CODES,
    RetryPolicy,
    async_retry_with_backoff,
    parse_retry_after,
)

ANTHROPIC_API_VERSION = "2023-06-01"


def _build_anthropic_payload(
    messages: Sequence[MultimodalMessage],
    *,
    model: str,
    config: GenerationConfig | None,
    stream: bool,
) -> dict[str, Any]:
    system_parts: list[str] = []
    wire_messages: list[dict[str, Any]] = []

    for msg in messages:
        if msg.role == "system":
            text = msg.combined_text().strip()
            if text:
                system_parts.append(text)
            continue

        blocks: list[dict[str, Any]] = []
        for part in msg.parts:
            if isinstance(part, TextPart):
                blocks.append({"type": "text", "text": part.text})
            elif isinstance(part, ImagePart):
                blocks.append(
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": part.mime_type,
                            "data": part.to_base64(),
                        },
                    }
                )
        wire_messages.append({"role": msg.role, "content": blocks})

    if not wire_messages:
        raise ValueError("At least one non-system message is required.")

    effective_cfg = config or GenerationConfig()
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": effective_cfg.max_output_tokens,
        "temperature": effective_cfg.temperature,
        "messages": wire_messages,
        "stream": stream,
    }
    if system_parts:
        payload["system"] = "\n\n".join(system_parts)
    return payload


def _http_error_to_provider_error(response: httpx.Response, body_text: str) -> ProviderError:
    status_code = response.status_code
    retry_after = parse_retry_after(response.headers.get("retry-after"))
    return ProviderError(
        f"Anthropic API error (HTTP {status_code}): {body_text[:400]}",
        provider="anthropic",
        upstream_status_code=status_code,
        retryable=status_code in RETRYABLE_STATUS_CODES,
        retry_after=retry_after,
    )


class AnthropicLLMProvider(BaseLLMProvider):
    """Anthropic Messages API adapter supporting multimodal images, SSE, and HTTP 529 retry."""

    provider_name = "anthropic"
    supports_vision = True

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "claude-sonnet-4-6",
        base_url: str = "https://api.anthropic.com",
        timeout_seconds: float = 60.0,
        retry_policy: RetryPolicy | None = None,
        http_client: httpx.AsyncClient | None = None,
        sleep_fn: Callable[[float], Any] | None = None,
    ) -> None:
        self.model_name = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._retry_policy = retry_policy or RetryPolicy()
        self._sleep_fn = sleep_fn
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout_seconds),
        )

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_API_VERSION,
            "content-type": "application/json",
        }

    def _endpoint_url(self) -> str:
        return f"{self._base_url}/v1/messages"

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def generate(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        payload = _build_anthropic_payload(
            messages,
            model=self.model_name,
            config=config,
            stream=False,
        )

        async def _call() -> dict[str, Any]:
            response = await self._client.post(
                self._endpoint_url(),
                headers=self._headers(),
                json=payload,
            )
            if response.status_code >= 400:
                raise _http_error_to_provider_error(response, response.text)
            return dict(response.json())

        retry_kwargs: dict[str, Any] = {
            "policy": self._retry_policy,
            "provider": self.provider_name,
            "operation_name": "messages.create",
        }
        if self._sleep_fn is not None:
            retry_kwargs["sleep_fn"] = self._sleep_fn

        data = await async_retry_with_backoff(_call, **retry_kwargs)
        text_parts = [
            block.get("text", "")
            for block in data.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        usage_raw = data.get("usage") or {}
        usage = TokenUsage(
            input_tokens=int(usage_raw.get("input_tokens", 0) or 0),
            output_tokens=int(usage_raw.get("output_tokens", 0) or 0),
        )
        return GenerationResult(
            text="".join(text_parts),
            model=str(data.get("model") or self.model_name),
            provider=self.provider_name,
            usage=usage,
            finish_reason=data.get("stop_reason"),
        )

    async def stream(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> AsyncIterator[StreamChunk]:
        payload = _build_anthropic_payload(
            messages,
            model=self.model_name,
            config=config,
            stream=True,
        )

        async def _open_stream() -> httpx.Response:
            request = self._client.build_request(
                "POST",
                self._endpoint_url(),
                headers=self._headers(),
                json=payload,
            )
            response = await self._client.send(request, stream=True)
            if response.status_code >= 400:
                body = (await response.aread()).decode("utf-8", errors="replace")
                await response.aclose()
                raise _http_error_to_provider_error(response, body)
            return response

        retry_kwargs: dict[str, Any] = {
            "policy": self._retry_policy,
            "provider": self.provider_name,
            "operation_name": "messages.stream",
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
                if not data_str or data_str == "[DONE]":
                    continue

                event = json.loads(data_str)
                event_type = event.get("type")

                if event_type == "message_start":
                    msg_usage = (event.get("message") or {}).get("usage") or {}
                    input_tokens = int(msg_usage.get("input_tokens", 0) or 0)
                elif event_type == "content_block_delta":
                    delta = event.get("delta") or {}
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        yield StreamChunk(delta=str(delta["text"]))
                elif event_type == "message_delta":
                    delta = event.get("delta") or {}
                    if delta.get("stop_reason"):
                        finish_reason = str(delta["stop_reason"])
                    delta_usage = event.get("usage") or {}
                    if "output_tokens" in delta_usage:
                        output_tokens = int(delta_usage.get("output_tokens", 0) or 0)
                elif event_type == "error":
                    err_obj = event.get("error") or {}
                    err_type = err_obj.get("type", "unknown_error")
                    raise ProviderError(
                        f"Anthropic stream error ({err_type}): {err_obj.get('message', '')}",
                        provider=self.provider_name,
                        upstream_status_code=529 if err_type == "overloaded_error" else 502,
                        retryable=err_type == "overloaded_error",
                    )
        finally:
            await response.aclose()

        yield StreamChunk(
            delta="",
            done=True,
            usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens),
            finish_reason=finish_reason or "end_turn",
        )
