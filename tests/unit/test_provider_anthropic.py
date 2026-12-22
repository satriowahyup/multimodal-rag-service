"""Unit tests for Anthropic Messages API adapter using `httpx.MockTransport`."""

from __future__ import annotations

import base64
import json

import httpx
import pytest

from multimodal_rag_service.exceptions import ProviderError
from multimodal_rag_service.providers.anthropic import (
    ANTHROPIC_API_VERSION,
    AnthropicLLMProvider,
)
from multimodal_rag_service.providers.base import (
    GenerationConfig,
    ImagePart,
    MultimodalMessage,
    TextPart,
)
from multimodal_rag_service.providers.resilience import RetryPolicy


async def test_anthropic_generate_multimodal_and_retries_http_529() -> None:
    png_bytes = b"\x89PNG\r\n\x1a\nclaude-chart"
    captured_requests: list[httpx.Request] = []
    sleeps: list[float] = []

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(request)
        if len(captured_requests) <= 2:
            return httpx.Response(
                529,
                json={
                    "type": "error",
                    "error": {"type": "overloaded_error", "message": "Overloaded"},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_123",
                "model": "claude-sonnet-4-6",
                "content": [{"type": "text", "text": "Q3 APAC margin is 24.8% [1]."}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 512, "output_tokens": 24},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = AnthropicLLMProvider(
        api_key="sk-ant-test",
        model="claude-sonnet-4-6",
        http_client=client,
        retry_policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.1, max_delay_seconds=1.0),
        sleep_fn=fake_sleep,
    )

    try:
        result = await provider.generate(
            [
                MultimodalMessage.text("system", "Be concise and grounded."),
                MultimodalMessage.multimodal(
                    "user",
                    [TextPart("Read chart."), ImagePart(data=png_bytes, mime_type="image/png")],
                ),
            ],
            config=GenerationConfig(temperature=0.0, max_output_tokens=300),
        )
    finally:
        await client.aclose()

    assert result.text == "Q3 APAC margin is 24.8% [1]."
    assert result.usage.input_tokens == 512
    assert result.usage.output_tokens == 24
    assert result.finish_reason == "end_turn"
    assert len(captured_requests) == 3
    assert len(sleeps) == 2

    req = captured_requests[0]
    assert req.headers["x-api-key"] == "sk-ant-test"
    assert req.headers["anthropic-version"] == ANTHROPIC_API_VERSION
    body = json.loads(req.content)
    assert body["system"] == "Be concise and grounded."
    assert body["messages"][0]["content"][1] == {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(png_bytes).decode("ascii"),
        },
    }


async def test_anthropic_fails_fast_on_401() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = AnthropicLLMProvider(
        api_key="bad-key",
        http_client=client,
        retry_policy=RetryPolicy(max_attempts=3),
    )

    try:
        with pytest.raises(ProviderError) as exc_info:
            await provider.generate([MultimodalMessage.text("user", "hi")])
    finally:
        await client.aclose()

    assert exc_info.value.upstream_status_code == 401
    assert calls == 1


async def test_anthropic_sse_stream_deltas_and_usage() -> None:
    sse_payload = "\n".join(
        [
            "event: message_start",
            'data: {"type": "message_start", "message": {"usage": {"input_tokens": 120}}}',
            "",
            "event: content_block_delta",
            "data: "
            + json.dumps(
                {
                    "type": "content_block_delta",
                    "delta": {"type": "text_delta", "text": "Hello "},
                }
            ),
            "",
            "event: content_block_delta",
            "data: "
            + json.dumps(
                {
                    "type": "content_block_delta",
                    "delta": {"type": "text_delta", "text": "Claude!"},
                }
            ),
            "",
            "event: message_delta",
            "data: "
            + json.dumps(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 9},
                }
            ),
            "",
            "event: message_stop",
            'data: {"type": "message_stop"}',
            "",
        ]
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_payload.encode("utf-8"),
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = AnthropicLLMProvider(api_key="sk-ant-test", http_client=client)

    try:
        chunks = [
            chunk async for chunk in provider.stream([MultimodalMessage.text("user", "Greet me.")])
        ]
    finally:
        await client.aclose()

    assert [c.delta for c in chunks if not c.done] == ["Hello ", "Claude!"]
    final = chunks[-1]
    assert final.done is True
    assert final.finish_reason == "end_turn"
    assert final.usage is not None
    assert final.usage.input_tokens == 120
    assert final.usage.output_tokens == 9
