"""Document and chunk API schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DocumentStatus = Literal["pending", "processing", "indexed", "failed"]
ChunkModality = Literal["text", "table", "chart"]


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    tenant_id: str
    filename: str
    content_type: str
    file_size_bytes: int
    sha256_hash: str
    status: DocumentStatus
    deduplicated: bool = False
    page_count: int | None = None
    chunk_count: int = 0
    modality_counts: dict[str, int] = Field(
        default_factory=lambda: {"text": 0, "table": 0, "chart": 0}
    )
    metadata: dict[str, Any] = Field(default_factory=dict)
    ingestion_meta: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime
    indexed_at: datetime | None = None


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    total: int
    limit: int
    offset: int


class DocumentChunkResponse(BaseModel):
    id: uuid.UUID
    chunk_index: int
    modality: ChunkModality
    page_number: int | None = None
    section_heading: str | None = None
    content: str
    token_count: int
    asset_id: uuid.UUID | None = None
    image_url: str | None = None
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentChunkListResponse(BaseModel):
    document_id: uuid.UUID
    total: int
    limit: int
    offset: int
    items: list[DocumentChunkResponse]
