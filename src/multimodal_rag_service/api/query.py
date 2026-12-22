"""Synchronous and SSE streaming Visual Grounded RAG query endpoints."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from multimodal_rag_service.api.deps import get_storage
from multimodal_rag_service.api.security import get_app_settings, get_tenant_id, require_api_key
from multimodal_rag_service.config import Settings
from multimodal_rag_service.db.session import get_db_session
from multimodal_rag_service.rag.service import RAGQueryService
from multimodal_rag_service.schemas.query import QueryRequest, QueryResponse
from multimodal_rag_service.storage.base import StorageBackend

router = APIRouter(
    prefix="/v1/query",
    tags=["query"],
    dependencies=[Depends(require_api_key)],
)


def _build_query_service(
    *,
    request: Request,
    settings: Settings,
    session: AsyncSession,
    storage: StorageBackend,
) -> RAGQueryService:
    return RAGQueryService(
        settings=settings,
        session=session,
        storage=storage,
        embedder_factory=getattr(request.app.state, "embedder_factory", None),
        llm_factory=getattr(request.app.state, "llm_factory", None),
    )


def _format_sse_frame(event_name: str, data: dict[str, object]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post("", response_model=QueryResponse)
async def execute_query(
    request: Request,
    payload: QueryRequest,
    tenant_id: str = Depends(get_tenant_id),
    settings: Settings = Depends(get_app_settings),
    session: AsyncSession = Depends(get_db_session),
    storage: StorageBackend = Depends(get_storage),
) -> QueryResponse:
    """Execute Hybrid RRF + Reranking + Visual Grounded Generation synchronously."""
    service = _build_query_service(
        request=request,
        settings=settings,
        session=session,
        storage=storage,
    )
    request_id = getattr(request.state, "request_id", None)
    return await service.query(tenant_id=tenant_id, payload=payload, request_id=request_id)


@router.post("/stream")
async def stream_query(
    request: Request,
    payload: QueryRequest,
    tenant_id: str = Depends(get_tenant_id),
    settings: Settings = Depends(get_app_settings),
    session: AsyncSession = Depends(get_db_session),
    storage: StorageBackend = Depends(get_storage),
) -> StreamingResponse:
    """Stream Hybrid RRF retrieval, tokens, validated citations, and telemetry via SSE."""
    service = _build_query_service(
        request=request,
        settings=settings,
        session=session,
        storage=storage,
    )
    request_id = getattr(request.state, "request_id", None)

    async def _event_stream() -> AsyncIterator[str]:
        async for event_name, data in service.stream_query(
            tenant_id=tenant_id,
            payload=payload,
            request_id=request_id,
        ):
            yield _format_sse_frame(event_name, data)

    headers = {
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }
    if request_id:
        headers["X-Request-ID"] = request_id

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream; charset=utf-8",
        headers=headers,
    )
