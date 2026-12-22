"""Unit tests for OpenAI-compatible LLM, fallback text embedder, and provider factory."""

from __future__ import annotations

import json
import math

import httpx
import pytest

from multimodal_rag_service.config import Settings
from multimodal_rag_service.exceptions import ProviderConfigurationError, ProviderError
from multimodal_rag_service.providers.anthropic import AnthropicLLMProvider
from multimodal_rag_service.providers.base import (
    EmbeddingInput,
    ImagePart,
    MultimodalMessage,
    TextPart,
)
from multimodal_rag_service.providers.factory import (
    create_embedding_provider,
    create_llm_provider,
)
from multimodal_rag_service.providers.gemini import (
    GeminiLLMProvider,
    GeminiMultimodalEmbedder,
)
from multimodal_rag_service.providers.openai_compat import (
    OpenAICompatibleEmbedder,
    OpenAICompatibleLLMProvider,
)
from multimodal_rag_service.providers.resilience import RetryPolicy


async def test_openai_compat_generate_multimodal_and_retry_after_429() -> None:
    png_bytes = b"\x89PNG\r\n\x1a\nopenai-chart"
    requests_seen: list[httpx.Request] = []
    sleeps: list[float] = []

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        if len(requests_seen) == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "1.5"},
                json={"error": {"message": "Rate limit reached"}},
            )
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "Chart peak is 27.1% [1]."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 210, "completion_tokens": 14},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleLLMProvider(
        model="gpt-4o-mini",
        api_key="sk-test",
        http_client=client,
        retry_policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.2, max_delay_seconds=5.0),
        sleep_fn=fake_sleep,
    )

    try:
        res = await provider.generate(
            [
                MultimodalMessage.multimodal(
                    "user",
                    [TextPart("Inspect chart."), ImagePart(data=png_bytes, mime_type="image/png")],
                )
            ]
        )
    finally:
        await client.aclose()

    assert res.text == "Chart peak is 27.1% [1]."
    assert res.usage.input_tokens == 210
    assert res.usage.output_tokens == 14
    assert sleeps == [1.5]
    assert requests_seen[0].headers["authorization"] == "Bearer sk-test"

    payload = json.loads(requests_seen[0].content)
    image_block = payload["messages"][0]["content"][1]
    assert image_block["type"] == "image_url"
    assert image_block["image_url"]["url"].startswith("data:image/png;base64,")


async def test_openai_compat_ollama_no_api_key_and_non_vision_fallback() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "model": "ollama/llama3.2",
                "choices": [{"message": {"content": "Text-only answer."}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 6},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleLLMProvider(
        model="ollama/llama3.2",
        base_url="http://localhost:11434/v1",
        api_key=None,
        supports_vision=False,
        http_client=client,
    )

    try:
        res = await provider.generate(
            [
                MultimodalMessage.multimodal(
                    "user",
                    [TextPart("Read caption."), ImagePart(data=b"png", mime_type="image/png")],
                )
            ]
        )
    finally:
        await client.aclose()

    assert res.text == "Text-only answer."
    assert "authorization" not in captured[0].headers
    body = json.loads(captured[0].content)
    assert isinstance(body["messages"][0]["content"], str)
    assert "visual attachment(s) omitted" in body["messages"][0]["content"]


async def test_openai_compat_sse_streaming() -> None:
    sse_lines = "\n".join(
        [
            'data: {"choices": [{"delta": {"content": "Hybrid "}, "finish_reason": null}]}',
            'data: {"choices": [{"delta": {"content": "RRF works."}, "finish_reason": "stop"}]}',
            'data: {"choices": [], "usage": {"prompt_tokens": 88, "completion_tokens": 7}}',
            "data: [DONE]",
            "",
        ]
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_lines.encode("utf-8"),
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleLLMProvider(
        model="gpt-4o-mini", api_key="sk-test", http_client=client
    )

    try:
        chunks = [
            chunk
            async for chunk in provider.stream([MultimodalMessage.text("user", "Stream test")])
        ]
    finally:
        await client.aclose()

    assert [c.delta for c in chunks if not c.done] == ["Hybrid ", "RRF works."]
    final = chunks[-1]
    assert final.done is True
    assert final.usage is not None
    assert final.usage.input_tokens == 88
    assert final.usage.output_tokens == 7


async def test_openai_compat_embedder_1536d_l2_normalized() -> None:
    dims = 1536
    raw = [6.0 if i == 0 else (8.0 if i == 1 else 0.0) for i in range(dims)]

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["dimensions"] == dims
        return httpx.Response(
            200,
            json={
                "model": "text-embedding-3-small",
                "data": [{"index": idx, "embedding": raw} for idx in range(len(body["input"]))],
                "usage": {"prompt_tokens": 30},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    embedder = OpenAICompatibleEmbedder(
        model="text-embedding-3-small",
        dimensions=dims,
        api_key="sk-test",
        http_client=client,
    )

    try:
        res = await embedder.embed_documents(
            [
                EmbeddingInput(text="Table row 1"),
                EmbeddingInput(text="Chart caption text", image_bytes=b"ignored-in-fallback"),
            ]
        )
        q_res = await embedder.embed_query("exact SKU code")
    finally:
        await client.aclose()

    assert len(res.vectors) == 2
    assert res.usage.embedding_tokens == 30
    assert len(q_res.vectors) == 1
    for vec in [*res.vectors, *q_res.vectors]:
        assert len(vec) == dims
        assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-6)
        assert vec[0] == pytest.approx(0.6)
        assert vec[1] == pytest.approx(0.8)


async def test_openai_compat_embedder_rejects_image_only_and_400_fails_fast() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"error": {"message": "Invalid model"}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    embedder = OpenAICompatibleEmbedder(api_key="sk-test", http_client=client)

    try:
        with pytest.raises(ValueError, match="text-only"):
            await embedder.embed_documents([EmbeddingInput(image_bytes=b"\x89PNG")])

        with pytest.raises(ProviderError) as exc_info:
            await embedder.embed_query("hello")
    finally:
        await client.aclose()

    assert exc_info.value.upstream_status_code == 400
    assert calls == 1


def test_provider_factory_creates_and_validates_providers() -> None:
    base_settings = Settings(
        _env_file=None,
        gemini_api_key="gem-key",
        anthropic_api_key="ant-key",
        openai_api_key="oai-key",
    )

    assert isinstance(create_llm_provider(base_settings, provider="gemini"), GeminiLLMProvider)
    assert isinstance(
        create_llm_provider(base_settings, provider="anthropic"), AnthropicLLMProvider
    )
    assert isinstance(
        create_llm_provider(base_settings, provider="openai_compatible", model="gpt-4o-mini"),
        OpenAICompatibleLLMProvider,
    )
    assert isinstance(
        create_embedding_provider(base_settings, provider="gemini"),
        GeminiMultimodalEmbedder,
    )
    assert isinstance(
        create_embedding_provider(
            base_settings, provider="openai_compatible", model="text-embedding-3-small"
        ),
        OpenAICompatibleEmbedder,
    )

    # Local Ollama allowed without OPENAI_API_KEY
    ollama_settings = Settings(
        _env_file=None,
        llm_provider="openai_compatible",
        llm_model="ollama/llama3.2",
        openai_base_url="http://localhost:11434/v1",
        openai_api_key=None,
    )
    assert isinstance(create_llm_provider(ollama_settings), OpenAICompatibleLLMProvider)

    # Missing keys raise ProviderConfigurationError
    empty_settings = Settings(
        _env_file=None, gemini_api_key=None, anthropic_api_key=None, openai_api_key=None
    )
    with pytest.raises(ProviderConfigurationError, match="GEMINI_API_KEY"):
        create_llm_provider(empty_settings, provider="gemini")
    with pytest.raises(ProviderConfigurationError, match="ANTHROPIC_API_KEY"):
        create_llm_provider(empty_settings, provider="anthropic")
    with pytest.raises(ProviderConfigurationError, match="OPENAI_API_KEY"):
        create_llm_provider(empty_settings, provider="openai_compatible")
    with pytest.raises(ProviderConfigurationError, match="Unsupported LLM provider"):
        create_llm_provider(base_settings, provider="unknown")
    with pytest.raises(ProviderConfigurationError, match="Unsupported embedding provider"):
        create_embedding_provider(base_settings, provider="anthropic")
