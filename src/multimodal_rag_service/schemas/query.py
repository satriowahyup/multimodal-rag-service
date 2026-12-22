"""Query, visual citation, retrieval debug, and SSE streaming schemas."""

from __future__ import annotations

import uuid
from typing import Literal

from pydantic import BaseModel, Field

from multimodal_rag_service.schemas.documents import ChunkModality

RetrievalMode = Literal["hybrid_rerank", "hybrid", "vector_only", "fts_only"]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    document_ids: list[uuid.UUID] | None = None
    modalities: list[ChunkModality] | None = None
    top_k: int = Field(default=20, ge=1, le=100)
    top_n: int = Field(default=5, ge=1, le=20)
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    provider: str | None = None
    model: str | None = None
    include_debug: bool = True


class CitationDTO(BaseModel):
    citation_index: int
    document_id: uuid.UUID
    filename: str
    chunk_id: uuid.UUID
    page_number: int | None = None
    modality: ChunkModality
    section_heading: str | None = None
    excerpt: str
    image_url: str | None = None


class UsageDTO(BaseModel):
    embedding_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0


class TimingsDTO(BaseModel):
    embed_ms: float = 0.0
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    ttft_ms: float = 0.0
    generate_ms: float = 0.0
    total_ms: float = 0.0


class RetrievalCandidateDebugDTO(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page_number: int | None = None
    modality: ChunkModality
    section_heading: str | None = None
    vector_rank: int | None = None
    vector_score: float | None = None
    fts_rank: int | None = None
    fts_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    selected: bool = False
    dropped_by_budget: bool = False
    image_attached: bool = False
    image_url: str | None = None


class RetrievalDebugDTO(BaseModel):
    retrieval_mode: RetrievalMode
    candidates_considered: int
    chunks_selected: int
    images_attached: int
    candidates: list[RetrievalCandidateDebugDTO] = Field(default_factory=list)


class QueryResponse(BaseModel):
    request_id: str | None = None
    answer: str
    abstained: bool = False
    abstention_reason: str | None = None
    citations: list[CitationDTO] = Field(default_factory=list)
    usage: UsageDTO = Field(default_factory=UsageDTO)
    timings_ms: TimingsDTO = Field(default_factory=TimingsDTO)
    retrieval_debug: RetrievalDebugDTO | None = None
