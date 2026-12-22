"""Unit tests for Gemini LLM & Native Multimodal Embedding adapters."""

from __future__ import annotations

import base64
import math
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors

from multimodal_rag_service.exceptions import ProviderError
from multimodal_rag_service.providers.base import (
    EmbeddingInput,
    GenerationConfig,
    ImagePart,
    MultimodalMessage,
    TextPart,
)
from multimodal_rag_service.providers.gemini import (
    GeminiLLMProvider,
    GeminiMultimodalEmbedder,
)
from multimodal_rag_service.providers.resilience import RetryPolicy


class _FakeGeminiClient:
    """In-memory stub mirroring `google.genai.Client.aio` surface."""

    def __init__(self, *, interactions_handler: Any = None, embed_handler: Any = None) -> None:
        self.interactions_calls: list[dict[str, Any]] = []
        self.embed_calls: list[dict[str, Any]] = []
        self._interactions_handler = interactions_handler
        self._embed_handler = embed_handler
        self.aio = SimpleNamespace(
            interactions=SimpleNamespace(create=self._create_interaction),
            models=SimpleNamespace(embed_content=self._embed_content),
        )

    async def _create_interaction(self, **kwargs: Any) -> Any:
        self.interactions_calls.append(kwargs)
        return await self._interactions_handler(**kwargs)

    async def _embed_content(self, **kwargs: Any) -> Any:
        self.embed_calls.append(kwargs)
        return await self._embed_handler(**kwargs)


def test_gemini_providers_always_disable_sdk_internal_retries() -> None:
    captured_kwargs: list[dict[str, Any]] = []

    def fake_factory(**kwargs: Any) -> _FakeGeminiClient:
        captured_kwargs.append(kwargs)
        return _FakeGeminiClient()

    GeminiLLMProvider(api_key="test-key", client_factory=fake_factory)
    GeminiMultimodalEmbedder(api_key="test-key", client_factory=fake_factory)

    assert len(captured_kwargs) == 2
    for kwargs in captured_kwargs:
        assert kwargs["api_key"] == "test-key"
        assert kwargs["http_options"]["retry_options"]["attempts"] == 1


async def test_gemini_generate_multimodal_payload_and_usage() -> None:
    png_bytes = b"\x89PNG\r\n\x1a\nchart-bytes"

    async def handler(**_kwargs: Any) -> Any:
        return SimpleNamespace(
            output_text="APAC Q3 margin is 24.8% [1].",
            status="completed",
            usage=SimpleNamespace(total_input_tokens=420, total_output_tokens=18),
        )

    fake_client = _FakeGeminiClient(interactions_handler=handler)
    provider = GeminiLLMProvider(api_key="test-key", model="gemini-4-hydrogen", client=fake_client)

    messages = [
        MultimodalMessage.text("system", "Answer strictly from provided sources."),
        MultimodalMessage.multimodal(
            "user",
            [
                TextPart("What is APAC Q3 margin?"),
                ImagePart(data=png_bytes, mime_type="image/png"),
            ],
        ),
    ]
    result = await provider.generate(
        messages,
        config=GenerationConfig(temperature=0.1, max_output_tokens=512),
    )

    assert result.text == "APAC Q3 margin is 24.8% [1]."
    assert result.provider == "gemini"
    assert result.model == "gemini-4-hydrogen"
    assert result.usage.input_tokens == 420
    assert result.usage.output_tokens == 18

    call = fake_client.interactions_calls[0]
    assert call["store"] is False
    assert call["stream"] is False
    assert call["system_instruction"] == "Answer strictly from provided sources."
    assert call["generation_config"] == {"temperature": 0.1, "max_output_tokens": 512}
    assert call["input"] == [
        {"type": "text", "text": "What is APAC Q3 margin?"},
        {
            "type": "image",
            "data": base64.b64encode(png_bytes).decode("ascii"),
            "mime_type": "image/png",
        },
    ]


async def test_gemini_stream_yields_deltas_and_final_usage() -> None:
    async def event_gen() -> AsyncIterator[Any]:
        yield SimpleNamespace(event_type="interaction.created")
        yield SimpleNamespace(
            event_type="step.delta",
            delta=SimpleNamespace(type="text", text="Margin "),
        )
        yield SimpleNamespace(
            event_type="step.delta",
            delta=SimpleNamespace(type="text", text="is 24.8%."),
        )
        yield SimpleNamespace(
            event_type="interaction.completed",
            interaction=SimpleNamespace(
                status="completed",
                usage=SimpleNamespace(total_input_tokens=300, total_output_tokens=12),
            ),
        )

    async def handler(**_kwargs: Any) -> Any:
        return event_gen()

    fake_client = _FakeGeminiClient(interactions_handler=handler)
    provider = GeminiLLMProvider(api_key="test-key", client=fake_client)

    chunks = [
        chunk
        async for chunk in provider.stream([MultimodalMessage.text("user", "Summarize margin.")])
    ]

    assert [c.delta for c in chunks if not c.done] == ["Margin ", "is 24.8%."]
    final = chunks[-1]
    assert final.done is True
    assert final.usage is not None
    assert final.usage.input_tokens == 300
    assert final.usage.output_tokens == 12
    assert fake_client.interactions_calls[0]["stream"] is True


async def test_gemini_retries_429_and_fails_fast_on_400() -> None:
    attempts = 0
    sleeps: list[float] = []

    async def fake_sleep(sec: float) -> None:
        sleeps.append(sec)

    async def flaky_handler(**_kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise genai_errors.APIError(429, {"error": {"message": "Quota exceeded"}})
        return SimpleNamespace(
            output_text="recovered",
            status="completed",
            usage=SimpleNamespace(total_input_tokens=10, total_output_tokens=5),
        )

    fake_client = _FakeGeminiClient(interactions_handler=flaky_handler)
    provider = GeminiLLMProvider(
        api_key="test-key",
        client=fake_client,
        retry_policy=RetryPolicy(max_attempts=3, base_delay_seconds=0.1, max_delay_seconds=1.0),
        sleep_fn=fake_sleep,
    )
    res = await provider.generate([MultimodalMessage.text("user", "hello")])
    assert res.text == "recovered"
    assert attempts == 2
    assert len(sleeps) == 1

    # Non-retryable 400 must fail on attempt 1
    bad_attempts = 0

    async def bad_handler(**_kwargs: Any) -> Any:
        nonlocal bad_attempts
        bad_attempts += 1
        raise genai_errors.APIError(400, {"error": {"message": "Invalid argument"}})

    bad_provider = GeminiLLMProvider(
        api_key="test-key",
        client=_FakeGeminiClient(interactions_handler=bad_handler),
        retry_policy=RetryPolicy(max_attempts=3),
        sleep_fn=fake_sleep,
    )
    with pytest.raises(ProviderError) as exc_info:
        await bad_provider.generate([MultimodalMessage.text("user", "bad")])
    assert exc_info.value.upstream_status_code == 400
    assert bad_attempts == 1


async def test_gemini_multimodal_embedder_1536d_l2_normalized() -> None:
    dims = 1536
    raw_vec = [3.0 if i == 0 else (4.0 if i == 1 else 0.0) for i in range(dims)]

    async def embed_handler(**kwargs: Any) -> Any:
        assert kwargs["config"].output_dimensionality == dims
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(
                    values=raw_vec,
                    statistics=SimpleNamespace(token_count=25),
                )
            ]
        )

    fake_client = _FakeGeminiClient(embed_handler=embed_handler)
    embedder = GeminiMultimodalEmbedder(
        api_key="test-key",
        model="gemini-embedding-2",
        dimensions=dims,
        client=fake_client,
    )

    doc_res = await embedder.embed_documents(
        [
            EmbeddingInput(text="Quarterly revenue text chunk."),
            EmbeddingInput(
                text="Chart Type: Bar Chart | Title: APAC Margin",
                image_bytes=b"\x89PNG\r\n\x1a\nchart",
                image_mime_type="image/png",
            ),
        ]
    )

    assert len(doc_res.vectors) == 2
    assert doc_res.dimensions == dims
    assert doc_res.usage.embedding_tokens == 50
    assert doc_res.usage.image_embeddings == 1
    for vec in doc_res.vectors:
        assert len(vec) == dims
        assert math.isclose(math.sqrt(sum(v * v for v in vec)), 1.0, rel_tol=1e-6)
        assert vec[0] == pytest.approx(0.6)
        assert vec[1] == pytest.approx(0.8)

    # Verify native multimodal list [text, Part] on chart call
    chart_call = fake_client.embed_calls[1]
    assert chart_call["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert isinstance(chart_call["contents"], list)
    assert chart_call["contents"][0] == "Chart Type: Bar Chart | Title: APAC Margin"
    assert chart_call["contents"][1].inline_data.mime_type == "image/png"

    query_res = await embedder.embed_query("What is APAC margin?")
    assert len(query_res.vectors) == 1
    assert fake_client.embed_calls[2]["config"].task_type == "RETRIEVAL_QUERY"
    assert math.isclose(math.sqrt(sum(v * v for v in query_res.vectors[0])), 1.0, rel_tol=1e-6)
