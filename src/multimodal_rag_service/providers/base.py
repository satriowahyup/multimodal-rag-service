"""Normalized provider contracts, multimodal message DTOs, and vector helpers."""

from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

MessageRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class TextPart:
    """Plain text content block."""

    text: str


@dataclass(frozen=True, slots=True)
class ImagePart:
    """Binary image content block (e.g., cropped PNG chart)."""

    data: bytes
    mime_type: str = "image/png"

    def to_base64(self) -> str:
        """Encode raw image bytes as standard ASCII base64."""
        return base64.b64encode(self.data).decode("ascii")

    def to_data_url(self) -> str:
        """Return an RFC 2397 data URL for OpenAI-compatible vision payloads."""
        return f"data:{self.mime_type};base64,{self.to_base64()}"


ContentPart = TextPart | ImagePart


@dataclass(frozen=True, slots=True)
class MultimodalMessage:
    """Provider-agnostic chat turn supporting interleaved text and images."""

    role: MessageRole
    parts: tuple[ContentPart, ...]

    @classmethod
    def text(cls, role: MessageRole, text: str) -> MultimodalMessage:
        return cls(role=role, parts=(TextPart(text=text),))

    @classmethod
    def multimodal(cls, role: MessageRole, parts: Sequence[ContentPart]) -> MultimodalMessage:
        return cls(role=role, parts=tuple(parts))

    def combined_text(self) -> str:
        """Concatenate all text parts in reading order."""
        return "\n".join(part.text for part in self.parts if isinstance(part, TextPart))


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Normalized token and multimodal image accounting across providers."""

    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0
    image_embeddings: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.embedding_tokens


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    """Common decoding parameters mapped onto each provider wire protocol."""

    temperature: float = 0.0
    max_output_tokens: int = 2048
    response_mime_type: str | None = None


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Completed non-streaming LLM generation response."""

    text: str
    model: str
    provider: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    finish_reason: str | None = None


@dataclass(frozen=True, slots=True)
class StreamChunk:
    """Incremental streaming token delta or terminal completion summary."""

    delta: str = ""
    done: bool = False
    usage: TokenUsage | None = None
    finish_reason: str | None = None


@dataclass(frozen=True, slots=True)
class EmbeddingInput:
    """Single item to embed: text, image, or native text+image pair."""

    text: str | None = None
    image_bytes: bytes | None = None
    image_mime_type: str = "image/png"

    def __post_init__(self) -> None:
        if (self.text is None or not self.text.strip()) and self.image_bytes is None:
            raise ValueError("EmbeddingInput must contain non-empty text, image_bytes, or both.")


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """Batch of L2-normalized dense embeddings with usage accounting."""

    vectors: list[list[float]]
    model: str
    provider: str
    dimensions: int
    usage: TokenUsage = field(default_factory=TokenUsage)


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """L2-normalize a vector (`v / ||v||_2`) for cosine similarity / MRL truncation."""
    arr = np.asarray(vector, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Vector must be a non-empty 1D sequence.")
    norm = float(np.linalg.norm(arr))
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError("Cannot L2-normalize a zero or non-finite vector.")
    normalized = arr / norm
    return normalized.astype(np.float64).tolist()


class BaseLLMProvider(ABC):
    """Abstract interface implemented by all 3 LLM wire-protocol adapters."""

    provider_name: str
    model_name: str
    supports_vision: bool = True

    @abstractmethod
    async def generate(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> GenerationResult:
        """Generate a complete response from multimodal messages."""

    @abstractmethod
    def stream(
        self,
        messages: Sequence[MultimodalMessage],
        *,
        config: GenerationConfig | None = None,
    ) -> AsyncIterator[StreamChunk]:
        """Yield streaming text deltas and a final `done=True` chunk with usage."""

    async def aclose(self) -> None:
        """Release underlying HTTP/SDK resources if owned by this provider."""
        return None


class BaseEmbeddingProvider(ABC):
    """Abstract interface for native multimodal and fallback text embedders."""

    provider_name: str
    model_name: str
    dimensions: int
    supports_multimodal: bool = False

    @abstractmethod
    async def embed_documents(self, items: Sequence[EmbeddingInput]) -> EmbeddingResult:
        """Embed document chunks (text, table, or chart text+PNG) as L2-normalized vectors."""

    @abstractmethod
    async def embed_query(self, query: str) -> EmbeddingResult:
        """Embed a user search query as an L2-normalized vector."""

    async def aclose(self) -> None:
        """Release underlying HTTP/SDK resources if owned by this provider."""
        return None
