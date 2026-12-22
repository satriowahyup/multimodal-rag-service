"""Integration checks for PostgreSQL constraints and cascade behavior."""

from __future__ import annotations

import os
import uuid

import pytest
from sqlalchemy import delete, func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from multimodal_rag_service.db.models import Document, DocumentChunk, VisualAsset


@pytest.mark.integration
async def test_tenant_deduplication_and_document_cascade_delete() -> None:
    database_url = os.getenv("TEST_DATABASE_URL")
    if not database_url:
        pytest.skip("Set TEST_DATABASE_URL to a dedicated migrated PostgreSQL database.")

    engine = create_async_engine(database_url, pool_pre_ping=True)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    document_id = uuid.uuid4()
    asset_id = uuid.uuid4()
    sha256_hash = uuid.uuid4().hex * 2

    try:
        async with engine.connect() as connection:
            extension_installed = await connection.scalar(
                text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
            )
        assert extension_installed, "Apply the initial migration before integration tests."

        async with session_factory() as session:
            document = Document(
                id=document_id,
                tenant_id="tenant-a",
                filename="source.pdf",
                content_type="application/pdf",
                file_size=100,
                sha256_hash=sha256_hash,
                storage_key=f"tenants/tenant-a/documents/{document_id}/source.pdf",
            )
            asset = VisualAsset(
                id=asset_id,
                document_id=document_id,
                tenant_id="tenant-a",
                page_number=1,
                storage_key=f"tenants/tenant-a/assets/{asset_id}/chart.png",
                sha256_hash=uuid.uuid4().hex * 2,
                width=640,
                height=400,
            )
            chunk = DocumentChunk(
                document_id=document_id,
                visual_asset=asset,
                tenant_id="tenant-a",
                chunk_index=0,
                page_number=1,
                modality="chart",
                content="Quarterly chart",
            )
            session.add_all([document, asset, chunk])
            await session.commit()

            duplicate = Document(
                tenant_id="tenant-a",
                filename="copy.pdf",
                content_type="application/pdf",
                file_size=100,
                sha256_hash=sha256_hash,
                storage_key=f"tenants/tenant-a/documents/{uuid.uuid4()}/copy.pdf",
            )
            session.add(duplicate)
            with pytest.raises(IntegrityError):
                await session.flush()
            await session.rollback()

            other_tenant_copy = Document(
                tenant_id="tenant-b",
                filename="source.pdf",
                content_type="application/pdf",
                file_size=100,
                sha256_hash=sha256_hash,
                storage_key=f"tenants/tenant-b/documents/{uuid.uuid4()}/source.pdf",
            )
            session.add(other_tenant_copy)
            await session.commit()

            await session.execute(delete(Document).where(Document.id == document_id))
            await session.commit()
            remaining_chunks = await session.scalar(
                select(func.count())
                .select_from(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
            )
            remaining_assets = await session.scalar(
                select(func.count())
                .select_from(VisualAsset)
                .where(VisualAsset.document_id == document_id)
            )
            assert remaining_chunks == 0
            assert remaining_assets == 0

            await session.execute(
                delete(Document).where(
                    Document.tenant_id == "tenant-b", Document.sha256_hash == sha256_hash
                )
            )
            await session.commit()
    finally:
        await engine.dispose()
