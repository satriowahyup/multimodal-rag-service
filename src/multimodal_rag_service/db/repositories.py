"""PostgreSQL 17 Hybrid RRF retrieval CTE and query log repositories."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from multimodal_rag_service.db.models import QueryLog
from multimodal_rag_service.schemas.query import RetrievalMode


@dataclass(slots=True)
class RetrievedCandidate:
    """Candidate chunk returned from Stage 1 retrieval and enriched through Stage 2."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    page_number: int | None
    modality: str
    section_heading: str | None
    content: str
    token_count: int
    asset_id: uuid.UUID | None = None
    asset_storage_key: str | None = None
    asset_mime_type: str | None = None
    vector_rank: int | None = None
    vector_score: float | None = None
    fts_rank: int | None = None
    fts_score: float | None = None
    rrf_score: float = 0.0
    rerank_score: float | None = None
    selected: bool = False
    dropped_by_budget: bool = False
    image_attached: bool = False

    @property
    def image_url(self) -> str | None:
        return f"/v1/assets/{self.asset_id}" if self.asset_id is not None else None


def _format_pgvector(vector: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(v):.8f}" for v in vector) + "]"


_HYBRID_RRF_SQL = text(
    """
    WITH filtered_chunks AS (
        SELECT
            c.id AS chunk_id,
            c.document_id,
            d.filename,
            c.page_number,
            c.modality,
            c.section_heading,
            c.content,
            c.token_count,
            c.visual_asset_id AS asset_id,
            va.storage_key AS asset_storage_key,
            va.mime_type AS asset_mime_type,
            c.embedding,
            c.search_vector
        FROM document_chunks c
        INNER JOIN documents d ON d.id = c.document_id
        LEFT JOIN visual_assets va ON va.id = c.visual_asset_id
        WHERE d.tenant_id = :tenant_id
          AND c.tenant_id = :tenant_id
          AND d.status = 'indexed'
          AND (:has_doc_filter = FALSE OR c.document_id = ANY(CAST(:document_ids AS uuid[])))
          AND (:has_mod_filter = FALSE OR c.modality = ANY(CAST(:modalities AS text[])))
    ),
    vector_hits AS (
        SELECT
            chunk_id,
            ROW_NUMBER() OVER (
                ORDER BY embedding <=> CAST(:query_vec AS vector) ASC
            ) AS vector_rank,
            (1.0 - (embedding <=> CAST(:query_vec AS vector))) AS vector_score
        FROM filtered_chunks
        WHERE :use_vector = TRUE
          AND embedding IS NOT NULL
        ORDER BY embedding <=> CAST(:query_vec AS vector) ASC
        LIMIT :top_k_vector
    ),
    fts_query AS (
        SELECT websearch_to_tsquery('simple', :query_text) AS q
    ),
    fts_hits AS (
        SELECT
            fc.chunk_id,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(fc.search_vector, fq.q) DESC, fc.chunk_id ASC
            ) AS fts_rank,
            ts_rank_cd(fc.search_vector, fq.q) AS fts_score
        FROM filtered_chunks fc
        CROSS JOIN fts_query fq
        WHERE :use_fts = TRUE
          AND fq.q <> ''::tsquery
          AND fc.search_vector @@ fq.q
        ORDER BY ts_rank_cd(fc.search_vector, fq.q) DESC, fc.chunk_id ASC
        LIMIT :top_k_fts
    ),
    fused AS (
        SELECT
            COALESCE(v.chunk_id, f.chunk_id) AS chunk_id,
            v.vector_rank,
            v.vector_score,
            f.fts_rank,
            f.fts_score,
            (
                COALESCE(
                    CAST(:w_vec AS double precision)
                    / (CAST(:rrf_k AS double precision) + v.vector_rank),
                    0.0
                )
                + COALESCE(
                    CAST(:w_fts AS double precision)
                    / (CAST(:rrf_k AS double precision) + f.fts_rank),
                    0.0
                )
            ) AS rrf_score
        FROM vector_hits v
        FULL OUTER JOIN fts_hits f ON f.chunk_id = v.chunk_id
    )
    SELECT
        fc.chunk_id,
        fc.document_id,
        fc.filename,
        fc.page_number,
        fc.modality,
        fc.section_heading,
        fc.content,
        fc.token_count,
        fc.asset_id,
        fc.asset_storage_key,
        fc.asset_mime_type,
        fused.vector_rank,
        fused.vector_score,
        fused.fts_rank,
        fused.fts_score,
        fused.rrf_score
    FROM fused
    INNER JOIN filtered_chunks fc ON fc.chunk_id = fused.chunk_id
    ORDER BY fused.rrf_score DESC, COALESCE(fused.vector_score, 0.0) DESC
    LIMIT :top_k
    """
)


class RetrievalRepository:
    """Executes tenant-scoped single-CTE Hybrid RRF retrieval on PostgreSQL 17."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def hybrid_search(
        self,
        *,
        tenant_id: str,
        query_text: str,
        query_vector: Sequence[float] | None,
        retrieval_mode: RetrievalMode = "hybrid_rerank",
        document_ids: list[uuid.UUID] | None = None,
        modalities: list[str] | None = None,
        top_k: int = 20,
        top_k_vector: int = 30,
        top_k_fts: int = 30,
        rrf_k: int = 60,
        vector_weight: float = 0.5,
        fts_weight: float = 0.5,
        hnsw_ef_search: int = 64,
    ) -> list[RetrievedCandidate]:
        """Run Vector-Only, FTS-Only, or Hybrid RRF retrieval strictly isolated by `tenant_id`."""
        use_vector = retrieval_mode in {"vector_only", "hybrid", "hybrid_rerank"} and (
            query_vector is not None
        )
        use_fts = retrieval_mode in {"fts_only", "hybrid", "hybrid_rerank"}

        eff_w_vec = vector_weight if use_vector else 0.0
        eff_w_fts = fts_weight if use_fts else 0.0
        if retrieval_mode == "vector_only":
            eff_w_vec, eff_w_fts = 1.0, 0.0
        elif retrieval_mode == "fts_only":
            eff_w_vec, eff_w_fts = 0.0, 1.0

        # Ensure HNSW search recall parameter is scoped to current transaction
        ef_val = max(1, int(hnsw_ef_search))
        await self._session.execute(text(f"SET LOCAL hnsw.ef_search = {ef_val}"))

        vec_literal = (
            _format_pgvector(query_vector)
            if query_vector is not None
            else _format_pgvector([0.0] * 1536)
        )

        params: dict[str, Any] = {
            "tenant_id": tenant_id,
            "has_doc_filter": bool(document_ids),
            "document_ids": [str(d) for d in document_ids] if document_ids else [],
            "has_mod_filter": bool(modalities),
            "modalities": list(modalities) if modalities else [],
            "query_vec": vec_literal,
            "query_text": query_text,
            "use_vector": use_vector,
            "use_fts": use_fts,
            "top_k_vector": max(1, top_k_vector),
            "top_k_fts": max(1, top_k_fts),
            "w_vec": eff_w_vec,
            "w_fts": eff_w_fts,
            "rrf_k": max(1, rrf_k),
            "top_k": max(1, top_k),
        }

        result = await self._session.execute(_HYBRID_RRF_SQL, params)
        rows = result.mappings().all()

        return [
            RetrievedCandidate(
                chunk_id=row["chunk_id"],
                document_id=row["document_id"],
                filename=str(row["filename"]),
                page_number=row["page_number"],
                modality=str(row["modality"]),
                section_heading=row["section_heading"],
                content=str(row["content"]),
                token_count=int(row["token_count"]),
                asset_id=row["asset_id"],
                asset_storage_key=row["asset_storage_key"],
                asset_mime_type=row["asset_mime_type"],
                vector_rank=int(row["vector_rank"]) if row["vector_rank"] is not None else None,
                vector_score=(
                    round(float(row["vector_score"]), 6)
                    if row["vector_score"] is not None
                    else None
                ),
                fts_rank=int(row["fts_rank"]) if row["fts_rank"] is not None else None,
                fts_score=(
                    round(float(row["fts_score"]), 6) if row["fts_score"] is not None else None
                ),
                rrf_score=round(float(row["rrf_score"] or 0.0), 6),
            )
            for row in rows
        ]


class QueryLogRepository:
    """Persists tenant-scoped query telemetry and cost logs."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_log(
        self,
        *,
        tenant_id: str,
        request_id: str | None,
        query: str,
        retrieval_mode: str,
        provider: str,
        model: str,
        abstained: bool,
        timings_ms: dict[str, Any],
        usage: dict[str, Any],
        cost_usd: float,
    ) -> QueryLog:
        entry = QueryLog(
            tenant_id=tenant_id,
            request_id=request_id,
            query=query,
            retrieval_mode=retrieval_mode,
            provider=provider,
            model=model,
            abstained=abstained,
            timings_ms=timings_ms,
            usage=usage,
            cost_usd=Decimal(f"{cost_usd:.8f}"),
        )
        self._session.add(entry)
        await self._session.commit()
        return entry
