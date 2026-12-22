"""Document upload, deduplication, status polling, chunk inspection, and deletion endpoints."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Query, Request, Response, UploadFile, status
from fastapi.responses import JSONResponse
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from multimodal_rag_service.api.deps import get_ingestion_dispatcher, get_storage
from multimodal_rag_service.api.security import get_app_settings, get_tenant_id, require_api_key
from multimodal_rag_service.config import Settings
from multimodal_rag_service.db.models import Document, DocumentChunk, VisualAsset
from multimodal_rag_service.db.session import get_db_session
from multimodal_rag_service.exceptions import ServiceError
from multimodal_rag_service.ingestion.parsers import EXTENSION_TO_MIME, resolve_parser
from multimodal_rag_service.ingestion.pipeline import IngestionDispatcher
from multimodal_rag_service.schemas.documents import (
    ChunkModality,
    DocumentChunkListResponse,
    DocumentChunkResponse,
    DocumentListResponse,
    DocumentResponse,
    DocumentStatus,
)
from multimodal_rag_service.storage.base import StorageBackend
from multimodal_rag_service.storage.local import build_tenant_storage_key

router = APIRouter(
    prefix="/v1/documents",
    tags=["documents"],
    dependencies=[Depends(require_api_key)],
)

_SAFE_STORAGE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_storage_filename(filename: str) -> str:
    base = Path(filename).name
    cleaned = _SAFE_STORAGE_NAME_RE.sub("_", base).strip("._")
    if not cleaned or cleaned in {".", ".."}:
        return "document.bin"
    return cleaned[:180]


def _serialize_document(doc: Document, *, deduplicated: bool = False) -> DocumentResponse:
    return DocumentResponse(
        id=doc.id,
        tenant_id=doc.tenant_id,
        filename=doc.filename,
        content_type=doc.content_type,
        file_size_bytes=doc.file_size,
        sha256_hash=doc.sha256_hash,
        status=doc.status,  # type: ignore[arg-type]
        deduplicated=deduplicated,
        page_count=doc.page_count,
        chunk_count=doc.chunk_count,
        modality_counts=dict(doc.modality_counts or {"text": 0, "table": 0, "chart": 0}),
        metadata=dict(doc.doc_metadata or {}),
        ingestion_meta=dict(doc.ingestion_meta or {}),
        error_message=doc.error_message,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
        indexed_at=doc.indexed_at,
    )


def _parse_metadata_json(raw_metadata: str | None) -> dict[str, Any]:
    if raw_metadata is None or not raw_metadata.strip():
        return {}
    try:
        parsed = json.loads(raw_metadata)
    except json.JSONDecodeError as exc:
        raise ServiceError(
            "metadata form field must be a valid JSON object.",
            code="INVALID_METADATA",
            status_code=status.HTTP_400_BAD_REQUEST,
        ) from exc
    if not isinstance(parsed, dict):
        raise ServiceError(
            "metadata form field must be a JSON object.",
            code="INVALID_METADATA",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    return parsed


def _resolve_content_type(filename: str, uploaded_content_type: str | None) -> str:
    ext = Path(filename).suffix.lower()
    if ext in EXTENSION_TO_MIME:
        return EXTENSION_TO_MIME[ext]
    if uploaded_content_type:
        return uploaded_content_type.split(";")[0].strip().lower()
    return "application/octet-stream"


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    metadata: str | None = Form(default=None),
    tenant_id: str = Depends(get_tenant_id),
    settings: Settings = Depends(get_app_settings),
    session: AsyncSession = Depends(get_db_session),
    storage: StorageBackend = Depends(get_storage),
    dispatcher: IngestionDispatcher = Depends(get_ingestion_dispatcher),
) -> JSONResponse:
    """Upload a PDF/DOCX/MD/TXT document with per-tenant SHA-256 deduplication."""
    filename = Path(file.filename or "").name
    if not filename:
        raise ServiceError(
            "Uploaded file must include a filename.",
            code="INVALID_FILENAME",
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    parser = resolve_parser(filename=filename, content_type=file.content_type)
    if parser is None:
        raise ServiceError(
            f"Unsupported media type for file {filename!r}. Supported: .pdf, .docx, .md, .txt.",
            code="UNSUPPORTED_MEDIA_TYPE",
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        )

    doc_metadata = _parse_metadata_json(metadata)
    payload = await file.read()
    file_size = len(payload)

    if file_size == 0:
        raise ServiceError(
            "Uploaded file cannot be empty.",
            code="EMPTY_FILE",
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    if file_size > settings.max_upload_size_bytes:
        raise ServiceError(
            f"File exceeds maximum allowed size of {settings.max_upload_size_mb} MB.",
            code="PAYLOAD_TOO_LARGE",
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
        )

    sha256_hash = hashlib.sha256(payload).hexdigest()
    resolved_mime = _resolve_content_type(filename, file.content_type)
    request_id = getattr(request.state, "request_id", None)

    existing = await session.scalar(
        select(Document).where(
            Document.tenant_id == tenant_id,
            Document.sha256_hash == sha256_hash,
        )
    )
    if existing is not None:
        if existing.status in {"pending", "processing", "indexed"}:
            dto = _serialize_document(existing, deduplicated=True)
            return JSONResponse(status_code=status.HTTP_200_OK, content=dto.model_dump(mode="json"))

        # Retry previously failed ingestion cleanly
        existing.status = "pending"
        existing.error_message = None
        existing.filename = filename
        existing.content_type = resolved_mime
        existing.file_size = file_size
        existing.chunk_count = 0
        existing.modality_counts = {"text": 0, "table": 0, "chart": 0}
        existing.doc_metadata = doc_metadata
        existing.indexed_at = None
        await session.execute(delete(DocumentChunk).where(DocumentChunk.document_id == existing.id))
        await session.execute(delete(VisualAsset).where(VisualAsset.document_id == existing.id))
        await storage.put(existing.storage_key, payload)
        await session.commit()
        await session.refresh(existing)
        dispatcher.enqueue(existing.id, request_id=request_id)
        dto = _serialize_document(existing, deduplicated=False)
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=dto.model_dump(mode="json"),
        )

    document_id = uuid.uuid4()
    storage_key = build_tenant_storage_key(
        tenant_id,
        "documents",
        str(document_id),
        _sanitize_storage_filename(filename),
    )
    await storage.put(storage_key, payload)

    document = Document(
        id=document_id,
        tenant_id=tenant_id,
        filename=filename,
        content_type=resolved_mime,
        file_size=file_size,
        sha256_hash=sha256_hash,
        storage_key=storage_key,
        status="pending",
        doc_metadata=doc_metadata,
        modality_counts={"text": 0, "table": 0, "chart": 0},
        ingestion_meta={},
    )
    session.add(document)
    await session.commit()
    await session.refresh(document)

    dispatcher.enqueue(document.id, request_id=request_id)
    dto = _serialize_document(document, deduplicated=False)
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content=dto.model_dump(mode="json"),
    )


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    status_filter: DocumentStatus | None = Query(default=None, alias="status"),
    tenant_id: str = Depends(get_tenant_id),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentListResponse:
    """Return a paginated, tenant-scoped list of documents."""
    filters = [Document.tenant_id == tenant_id]
    if status_filter is not None:
        filters.append(Document.status == status_filter)

    total = int(
        await session.scalar(select(func.count()).select_from(Document).where(*filters)) or 0
    )
    rows = (
        await session.scalars(
            select(Document)
            .where(*filters)
            .order_by(Document.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
    ).all()
    return DocumentListResponse(
        items=[_serialize_document(doc) for doc in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: uuid.UUID,
    tenant_id: str = Depends(get_tenant_id),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentResponse:
    """Retrieve a single tenant-owned document and its ingestion telemetry."""
    doc = await session.scalar(
        select(Document).where(Document.id == document_id, Document.tenant_id == tenant_id)
    )
    if doc is None:
        raise ServiceError(
            f"Document {document_id} was not found.",
            code="DOCUMENT_NOT_FOUND",
            status_code=status.HTTP_404_NOT_FOUND,
        )
    return _serialize_document(doc)


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    document_id: uuid.UUID,
    tenant_id: str = Depends(get_tenant_id),
    session: AsyncSession = Depends(get_db_session),
    storage: StorageBackend = Depends(get_storage),
) -> Response:
    """Delete a tenant-owned document, cascading DB records and cleaning up stored files."""
    doc = await session.scalar(
        select(Document).where(Document.id == document_id, Document.tenant_id == tenant_id)
    )
    if doc is None:
        raise ServiceError(
            f"Document {document_id} was not found.",
            code="DOCUMENT_NOT_FOUND",
            status_code=status.HTTP_404_NOT_FOUND,
        )

    asset_keys = list(
        (
            await session.scalars(
                select(VisualAsset.storage_key).where(
                    VisualAsset.document_id == document_id,
                    VisualAsset.tenant_id == tenant_id,
                )
            )
        ).all()
    )
    doc_storage_key = doc.storage_key

    await session.execute(
        delete(Document).where(Document.id == document_id, Document.tenant_id == tenant_id)
    )
    await session.commit()

    for key in [*asset_keys, doc_storage_key]:
        await storage.delete(key)

    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{document_id}/chunks", response_model=DocumentChunkListResponse)
async def list_document_chunks(
    document_id: uuid.UUID,
    modality: ChunkModality | None = Query(default=None),
    page_number: int | None = Query(default=None, ge=1),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    tenant_id: str = Depends(get_tenant_id),
    session: AsyncSession = Depends(get_db_session),
) -> DocumentChunkListResponse:
    """Inspect indexed chunks for a tenant-owned document filtered by modality or page."""
    doc_exists = await session.scalar(
        select(Document.id).where(Document.id == document_id, Document.tenant_id == tenant_id)
    )
    if doc_exists is None:
        raise ServiceError(
            f"Document {document_id} was not found.",
            code="DOCUMENT_NOT_FOUND",
            status_code=status.HTTP_404_NOT_FOUND,
        )

    filters = [
        DocumentChunk.document_id == document_id,
        DocumentChunk.tenant_id == tenant_id,
    ]
    if modality is not None:
        filters.append(DocumentChunk.modality == modality)
    if page_number is not None:
        filters.append(DocumentChunk.page_number == page_number)

    total = int(
        await session.scalar(select(func.count()).select_from(DocumentChunk).where(*filters)) or 0
    )
    rows = (
        await session.scalars(
            select(DocumentChunk)
            .where(*filters)
            .order_by(DocumentChunk.chunk_index.asc())
            .limit(limit)
            .offset(offset)
        )
    ).all()

    items = [
        DocumentChunkResponse(
            id=chunk.id,
            chunk_index=chunk.chunk_index,
            modality=chunk.modality,  # type: ignore[arg-type]
            page_number=chunk.page_number,
            section_heading=chunk.section_heading,
            content=chunk.content,
            token_count=chunk.token_count,
            asset_id=chunk.visual_asset_id,
            image_url=f"/v1/assets/{chunk.visual_asset_id}" if chunk.visual_asset_id else None,
            raw_metadata=dict(chunk.raw_metadata or {}),
        )
        for chunk in rows
    ]
    return DocumentChunkListResponse(
        document_id=document_id,
        total=total,
        limit=limit,
        offset=offset,
        items=items,
    )
