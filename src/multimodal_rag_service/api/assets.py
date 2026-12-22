"""Tenant-isolated binary image asset serving endpoint (`GET /v1/assets/{asset_id}`)."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from multimodal_rag_service.api.deps import get_storage
from multimodal_rag_service.api.security import get_tenant_id, require_api_key
from multimodal_rag_service.db.models import Document, VisualAsset
from multimodal_rag_service.db.session import get_db_session
from multimodal_rag_service.exceptions import ServiceError
from multimodal_rag_service.storage.base import StorageBackend

router = APIRouter(
    prefix="/v1/assets",
    tags=["assets"],
    dependencies=[Depends(require_api_key)],
)


@router.get("/{asset_id}")
async def get_visual_asset(
    asset_id: uuid.UUID,
    tenant_id: str = Depends(get_tenant_id),
    session: AsyncSession = Depends(get_db_session),
    storage: StorageBackend = Depends(get_storage),
) -> Response:
    """Serve an original cropped chart PNG/JPEG only to its owning tenant."""
    asset = await session.scalar(
        select(VisualAsset)
        .join(Document, VisualAsset.document_id == Document.id)
        .where(
            VisualAsset.id == asset_id,
            VisualAsset.tenant_id == tenant_id,
            Document.tenant_id == tenant_id,
        )
    )
    if asset is None:
        raise ServiceError(
            f"Visual asset {asset_id} was not found.",
            code="ASSET_NOT_FOUND",
            status_code=status.HTTP_404_NOT_FOUND,
        )

    try:
        binary = await storage.get(asset.storage_key)
    except FileNotFoundError as exc:
        raise ServiceError(
            f"Visual asset {asset_id} binary payload is missing.",
            code="ASSET_NOT_FOUND",
            status_code=status.HTTP_404_NOT_FOUND,
        ) from exc

    return Response(
        content=binary,
        media_type=asset.mime_type,
        headers={
            "ETag": f'"{asset.sha256_hash}"',
            "Cache-Control": "public, max-age=86400",
        },
    )
