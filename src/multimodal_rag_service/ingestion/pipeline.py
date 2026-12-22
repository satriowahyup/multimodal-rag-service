"""Async multimodal ingestion pipeline and bounded in-process background dispatcher."""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from multimodal_rag_service.config import Settings
from multimodal_rag_service.db.models import Document, DocumentChunk, VisualAsset
from multimodal_rag_service.ingestion.captioner import VisualCaptioner
from multimodal_rag_service.ingestion.chunker import ChunkCandidate, DocumentChunker, count_tokens
from multimodal_rag_service.ingestion.parsers import ParsedElement, resolve_parser
from multimodal_rag_service.ingestion.visual_filter import FilteredVisualAsset, VisualAssetFilter
from multimodal_rag_service.logging import get_logger, request_log_context
from multimodal_rag_service.providers.base import (
    BaseEmbeddingProvider,
    BaseLLMProvider,
    EmbeddingInput,
)
from multimodal_rag_service.providers.factory import (
    create_embedding_provider,
    create_llm_provider,
)
from multimodal_rag_service.providers.pricing import estimate_total_cost_usd
from multimodal_rag_service.storage.base import StorageBackend
from multimodal_rag_service.storage.local import build_tenant_storage_key

logger = get_logger(__name__)


class IngestionPipeline:
    """Orchestrates parse -> visual filter -> caption/scan fallback -> chunk -> embed -> commit."""

    def __init__(
        self,
        *,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
        storage: StorageBackend,
        caption_llm_factory: Callable[[], BaseLLMProvider] | None = None,
        embedder_factory: Callable[[], BaseEmbeddingProvider] | None = None,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._storage = storage
        self._caption_llm_factory = caption_llm_factory
        self._embedder_factory = embedder_factory
        self._visual_filter = VisualAssetFilter(
            min_width_px=settings.visual_min_width_px,
            min_height_px=settings.visual_min_height_px,
            max_side_px=settings.visual_max_image_side_px,
        )
        self._chunker = DocumentChunker(
            target_tokens=settings.chunk_target_tokens,
            max_tokens=settings.chunk_max_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
            table_max_intact_tokens=settings.table_max_intact_tokens,
        )

    def _build_caption_llm(self) -> BaseLLMProvider:
        if self._caption_llm_factory is not None:
            return self._caption_llm_factory()
        return create_llm_provider(self._settings, model=self._settings.caption_model)

    def _build_embedder(self) -> BaseEmbeddingProvider:
        if self._embedder_factory is not None:
            return self._embedder_factory()
        return create_embedding_provider(self._settings)

    async def process_document(
        self,
        document_id: uuid.UUID,
        *,
        request_id: str | None = None,
    ) -> Document:
        """Execute async ingestion state machine (`pending -> processing -> indexed|failed`)."""
        async with self._session_factory() as session:
            doc = await session.scalar(select(Document).where(Document.id == document_id))
            if doc is None:
                raise LookupError(f"Document {document_id} not found for ingestion.")
            tenant_id = doc.tenant_id
            filename = doc.filename
            content_type = doc.content_type
            storage_key = doc.storage_key
            doc.status = "processing"
            doc.error_message = None
            await session.commit()

        caption_llm: BaseLLMProvider | None = None
        embedder: BaseEmbeddingProvider | None = None
        stored_asset_keys: list[str] = []

        with request_log_context(request_id=request_id, tenant_id=tenant_id):
            try:
                file_bytes = await self._storage.get(storage_key)

                # 1. Parse document off event loop
                t_parse = time.perf_counter()
                parser = resolve_parser(
                    filename=filename,
                    content_type=content_type,
                    enable_scanned_page_detection=self._settings.enable_scanned_page_vlm_fallback,
                    max_image_side_px=self._settings.visual_max_image_side_px,
                )
                if parser is None:
                    raise ValueError(f"Unsupported document format: {filename} ({content_type})")
                parsed = await asyncio.to_thread(parser.parse, file_bytes, filename)
                parse_ms = round((time.perf_counter() - t_parse) * 1000.0, 2)

                # Partition parsed elements
                text_elements: list[ParsedElement] = []
                table_elements: list[ParsedElement] = []
                chart_elements: list[ParsedElement] = []
                scanned_elements: list[ParsedElement] = []

                for elem in parsed.elements:
                    if elem.modality == "text":
                        text_elements.append(elem)
                    elif elem.modality == "table":
                        table_elements.append(elem)
                    elif elem.modality == "chart":
                        chart_elements.append(elem)
                    elif elem.modality == "scanned_page":
                        scanned_elements.append(elem)

                # 2. Filter visual noise & deduplicate repeated logos
                filtered_assets: list[FilteredVisualAsset] = await asyncio.to_thread(
                    self._visual_filter.filter_elements, chart_elements
                )

                # 3. 1x VLM Chart Captioning + Zero-GPU Scanned-Page VLM Fallback
                t_caption = time.perf_counter()
                caption_in_tokens = 0
                caption_out_tokens = 0
                scanned_pages_processed = 0
                scanned_pages_truncated = 0
                caption_model_name = self._settings.caption_model

                needs_vlm = bool(filtered_assets) or (
                    bool(scanned_elements) and self._settings.enable_scanned_page_vlm_fallback
                )
                chart_chunks: list[ChunkCandidate] = []
                asset_records: list[tuple[uuid.UUID, FilteredVisualAsset, str, str]] = []

                if needs_vlm:
                    caption_llm = self._build_caption_llm()
                    caption_model_name = caption_llm.model_name
                    captioner = VisualCaptioner(
                        caption_llm,
                        max_scanned_pages_per_doc=self._settings.max_scanned_pages_per_doc,
                    )

                    if scanned_elements and self._settings.enable_scanned_page_vlm_fallback:
                        scan_res = await captioner.extract_scanned_pages(
                            scanned_elements,
                            filename=filename,
                        )
                        scanned_pages_processed = scan_res.pages_processed
                        scanned_pages_truncated = scan_res.pages_truncated
                        caption_in_tokens += scan_res.usage.input_tokens
                        caption_out_tokens += scan_res.usage.output_tokens
                        for sub in scan_res.elements:
                            if sub.modality == "table":
                                table_elements.append(sub)
                            elif sub.modality == "text":
                                text_elements.append(sub)

                    for asset_idx, asset in enumerate(filtered_assets):
                        asset_id = uuid.uuid4()
                        asset_key = build_tenant_storage_key(
                            tenant_id, "assets", str(asset_id), "chart.png"
                        )
                        await self._storage.put(asset_key, asset.png_bytes)
                        stored_asset_keys.append(asset_key)

                        cap = await captioner.caption_chart(
                            asset.png_bytes,
                            mime_type=asset.mime_type,
                            section_heading=asset.element.section_heading,
                            page_number=asset.element.page_number,
                        )
                        caption_in_tokens += cap.usage.input_tokens
                        caption_out_tokens += cap.usage.output_tokens

                        asset_records.append((asset_id, asset, asset_key, cap.caption_text))
                        chart_chunks.append(
                            ChunkCandidate(
                                modality="chart",
                                content=cap.caption_text,
                                page_number=asset.element.page_number,
                                section_heading=asset.element.section_heading,
                                token_count=max(1, count_tokens(cap.caption_text)),
                                raw_metadata={
                                    "width_px": asset.width,
                                    "height_px": asset.height,
                                    "bbox": asset.element.bbox,
                                    "chart_type": cap.structured_json.get("chart_type"),
                                    "structured_caption": cap.structured_json,
                                },
                                image_bytes=asset.png_bytes,
                                image_mime_type=asset.mime_type,
                                visual_asset_index=asset_idx,
                            )
                        )
                caption_ms = round((time.perf_counter() - t_caption) * 1000.0, 2)

                # 4. Structure-aware chunking
                all_chunks: list[ChunkCandidate] = []
                all_chunks.extend(self._chunker.chunk_text_elements(text_elements))
                for tbl_elem in table_elements:
                    all_chunks.extend(self._chunker.chunk_table_element(tbl_elem))
                all_chunks.extend(chart_chunks)

                # Deterministic ordering by page_number, then original appearance
                all_chunks.sort(key=lambda c: c.page_number)

                # 5. Dual-path Multimodal Embedding
                t_embed = time.perf_counter()
                embedder = self._build_embedder()
                embed_inputs = [
                    EmbeddingInput(
                        text=chunk.content,
                        image_bytes=chunk.image_bytes if embedder.supports_multimodal else None,
                        image_mime_type=chunk.image_mime_type,
                    )
                    for chunk in all_chunks
                ]
                emb_result = await embedder.embed_documents(embed_inputs)
                embed_ms = round((time.perf_counter() - t_embed) * 1000.0, 2)

                ingestion_cost_usd = estimate_total_cost_usd(
                    generation_model=caption_model_name if needs_vlm else None,
                    embedding_model=emb_result.model,
                    input_tokens=caption_in_tokens,
                    output_tokens=caption_out_tokens,
                    embedding_tokens=emb_result.usage.embedding_tokens,
                    image_embeddings=emb_result.usage.image_embeddings,
                )

                modality_counts = {"text": 0, "table": 0, "chart": 0}
                for chunk in all_chunks:
                    modality_counts[chunk.modality] += 1

                # 6. Atomic DB persistence
                async with self._session_factory() as session:
                    doc = await session.scalar(select(Document).where(Document.id == document_id))
                    if doc is None:
                        raise LookupError(f"Document {document_id} was deleted during ingestion.")

                    # Clear any prior partial state (e.g., retry after failed)
                    await session.execute(
                        delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
                    )
                    await session.execute(
                        delete(VisualAsset).where(VisualAsset.document_id == document_id)
                    )

                    asset_id_by_index: dict[int, uuid.UUID] = {}
                    for idx, (asset_id, asset, asset_key, caption_text) in enumerate(asset_records):
                        asset_id_by_index[idx] = asset_id
                        session.add(
                            VisualAsset(
                                id=asset_id,
                                document_id=document_id,
                                tenant_id=tenant_id,
                                page_number=asset.element.page_number,
                                storage_key=asset_key,
                                mime_type=asset.mime_type,
                                sha256_hash=asset.sha256_hash,
                                width=asset.width,
                                height=asset.height,
                                file_size_bytes=len(asset.png_bytes),
                                bbox=asset.element.bbox,
                                caption=caption_text,
                            )
                        )

                    for chunk_idx, (chunk, vector) in enumerate(
                        zip(all_chunks, emb_result.vectors, strict=True)
                    ):
                        linked_asset_id = (
                            asset_id_by_index.get(chunk.visual_asset_index)
                            if chunk.visual_asset_index is not None
                            else None
                        )
                        session.add(
                            DocumentChunk(
                                document_id=document_id,
                                visual_asset_id=linked_asset_id,
                                tenant_id=tenant_id,
                                chunk_index=chunk_idx,
                                page_number=chunk.page_number,
                                section_heading=chunk.section_heading,
                                modality=chunk.modality,
                                content=chunk.content,
                                raw_metadata=chunk.raw_metadata,
                                token_count=chunk.token_count,
                                embedding=vector,
                                embedding_model=emb_result.model,
                            )
                        )

                    doc.status = "indexed"
                    doc.error_message = None
                    doc.page_count = parsed.page_count
                    doc.chunk_count = len(all_chunks)
                    doc.modality_counts = modality_counts
                    doc.indexed_at = datetime.now(UTC)
                    doc.ingestion_meta = {
                        "parse_ms": parse_ms,
                        "caption_ms": caption_ms,
                        "embed_ms": embed_ms,
                        "embedding_model": emb_result.model,
                        "caption_model": caption_model_name if needs_vlm else None,
                        "scanned_pages_processed": scanned_pages_processed,
                        "scanned_pages_truncated": scanned_pages_truncated,
                        "ingestion_cost_usd": ingestion_cost_usd,
                    }
                    await session.commit()
                    await session.refresh(doc)

                    logger.info(
                        "document_indexed",
                        document_id=str(document_id),
                        chunk_count=len(all_chunks),
                        modality_counts=modality_counts,
                        parse_ms=parse_ms,
                        caption_ms=caption_ms,
                        embed_ms=embed_ms,
                        ingestion_cost_usd=ingestion_cost_usd,
                    )
                    return doc

            except Exception as exc:
                # Best-effort cleanup of newly uploaded asset crops on failure
                for key in stored_asset_keys:
                    with contextlib.suppress(Exception):
                        await self._storage.delete(key)

                logger.exception(
                    "document_ingestion_failed",
                    document_id=str(document_id),
                    error=str(exc),
                )
                async with self._session_factory() as session:
                    doc = await session.scalar(select(Document).where(Document.id == document_id))
                    if doc is not None:
                        doc.status = "failed"
                        doc.error_message = str(exc)[:2000]
                        await session.commit()
                        await session.refresh(doc)
                        return doc
                raise
            finally:
                if caption_llm is not None:
                    await caption_llm.aclose()
                if embedder is not None:
                    await embedder.aclose()


class IngestionDispatcher:
    """Bounded in-process async task dispatcher with graceful shutdown (ADR-007)."""

    def __init__(self, pipeline: IngestionPipeline, *, max_concurrency: int = 4) -> None:
        self._pipeline = pipeline
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._tasks: set[asyncio.Task[Any]] = set()

    def enqueue(
        self, document_id: uuid.UUID, *, request_id: str | None = None
    ) -> asyncio.Task[Any]:
        """Schedule asynchronous ingestion bounded by `max_concurrency`."""

        async def _runner() -> Any:
            async with self._semaphore:
                return await self._pipeline.process_document(document_id, request_id=request_id)

        task = asyncio.create_task(_runner(), name=f"ingest-{document_id}")
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def wait_all(self) -> None:
        """Await all currently scheduled background tasks (useful in tests & shutdown)."""
        if not self._tasks:
            return
        await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def shutdown(self, *, timeout_seconds: float = 10.0) -> None:
        """Gracefully drain or cancel in-flight ingestion tasks on application shutdown."""
        if not self._tasks:
            return
        pending = list(self._tasks)
        done, still_pending = await asyncio.wait(pending, timeout=timeout_seconds)
        _ = done
        for task in still_pending:
            task.cancel()
        if still_pending:
            await asyncio.gather(*still_pending, return_exceptions=True)
