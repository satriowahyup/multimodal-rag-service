"""Stage-1 Hybrid RRF + Stage-2 Reranking + Abstention Guard orchestration."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field

from multimodal_rag_service.config import Settings
from multimodal_rag_service.db.repositories import RetrievalRepository, RetrievedCandidate
from multimodal_rag_service.providers.base import BaseEmbeddingProvider, TokenUsage
from multimodal_rag_service.rag.reranker import BaseReranker
from multimodal_rag_service.schemas.query import RetrievalMode

DEFAULT_ABSTENTION_MESSAGE = (
    "I cannot answer this question based on the indexed documents in this workspace. "
    "No sufficiently relevant supporting evidence was found."
)


@dataclass(slots=True)
class RetrievalOutcome:
    """Combined Stage-1 and Stage-2 retrieval results, timings, and abstention status."""

    all_candidates: list[RetrievedCandidate] = field(default_factory=list)
    top_candidates: list[RetrievedCandidate] = field(default_factory=list)
    abstained: bool = False
    abstention_reason: str | None = None
    embed_ms: float = 0.0
    retrieve_ms: float = 0.0
    rerank_ms: float = 0.0
    embedding_model: str = ""
    embedding_tokens: int = 0
    rerank_usage: TokenUsage = field(default_factory=TokenUsage)


def evaluate_abstention(
    *,
    candidates: list[RetrievedCandidate],
    retrieval_mode: RetrievalMode,
    rerank_threshold: float,
    vector_threshold: float,
    fts_threshold: float,
) -> tuple[bool, str | None]:
    """Determine whether evidence is too weak and generation must short-circuit (SPEC.md 5.2)."""
    if not candidates:
        return True, "No indexed chunks matched the query in this tenant workspace."

    if retrieval_mode == "hybrid_rerank":
        max_rerank = max(
            (c.rerank_score for c in candidates if c.rerank_score is not None),
            default=0.0,
        )
        if max_rerank < rerank_threshold:
            return (
                True,
                f"Maximum rerank relevance ({max_rerank:.3f}) is below threshold "
                f"({rerank_threshold:.2f}).",
            )
        return False, None

    max_vec = max((c.vector_score for c in candidates if c.vector_score is not None), default=0.0)
    max_fts = max((c.fts_score for c in candidates if c.fts_score is not None), default=0.0)

    if retrieval_mode == "fts_only":
        if max_fts < fts_threshold:
            return (
                True,
                f"Maximum lexical score ({max_fts:.3f}) is below threshold ({fts_threshold:.2f}).",
            )
        return False, None

    if max_vec < vector_threshold and max_fts < fts_threshold:
        return (
            True,
            f"Maximum vector score ({max_vec:.3f} < {vector_threshold:.2f}) and "
            f"lexical score ({max_fts:.3f} < {fts_threshold:.2f}) are below thresholds.",
        )
    return False, None


class HybridRetriever:
    """Two-stage tenant-scoped retrieval engine with Abstention Guard."""

    def __init__(
        self,
        *,
        settings: Settings,
        repository: RetrievalRepository,
        embedder: BaseEmbeddingProvider | None,
        reranker: BaseReranker,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._embedder = embedder
        self._reranker = reranker

    async def retrieve(
        self,
        *,
        tenant_id: str,
        query: str,
        retrieval_mode: RetrievalMode,
        document_ids: list[uuid.UUID] | None = None,
        modalities: list[str] | None = None,
        top_k: int | None = None,
        top_n: int | None = None,
    ) -> RetrievalOutcome:
        """Execute Embed -> PostgreSQL Hybrid RRF CTE -> Rerank -> Abstention Guard."""
        effective_top_k = top_k or self._settings.retrieval_top_k
        effective_top_n = min(top_n or self._settings.retrieval_top_n, effective_top_k)

        query_vector: list[float] | None = None
        embed_ms = 0.0
        embedding_tokens = 0
        embedding_model = self._settings.embedding_model

        if retrieval_mode != "fts_only":
            if self._embedder is None:
                raise RuntimeError("Embedding provider is required for vector/hybrid retrieval.")
            t_embed = time.perf_counter()
            emb_res = await self._embedder.embed_query(query)
            embed_ms = round((time.perf_counter() - t_embed) * 1000.0, 2)
            query_vector = emb_res.vectors[0]
            embedding_tokens = emb_res.usage.embedding_tokens
            embedding_model = emb_res.model

        t_retrieve = time.perf_counter()
        candidates = await self._repository.hybrid_search(
            tenant_id=tenant_id,
            query_text=query,
            query_vector=query_vector,
            retrieval_mode=retrieval_mode,
            document_ids=document_ids,
            modalities=modalities,
            top_k=effective_top_k,
            top_k_vector=self._settings.retrieval_top_k_vector,
            top_k_fts=self._settings.retrieval_top_k_fts,
            rrf_k=self._settings.retrieval_rrf_k,
            vector_weight=self._settings.retrieval_vector_weight,
            fts_weight=self._settings.retrieval_fts_weight,
            hnsw_ef_search=self._settings.hnsw_ef_search,
        )
        retrieve_ms = round((time.perf_counter() - t_retrieve) * 1000.0, 2)

        t_rerank = time.perf_counter()
        top_candidates, rerank_usage = await self._reranker.rerank(
            query,
            candidates,
            top_n=effective_top_n,
        )
        rerank_ms = round((time.perf_counter() - t_rerank) * 1000.0, 2)

        abstained, abstention_reason = evaluate_abstention(
            candidates=top_candidates,
            retrieval_mode=retrieval_mode,
            rerank_threshold=self._settings.abstention_rerank_threshold,
            vector_threshold=self._settings.abstention_vector_threshold,
            fts_threshold=self._settings.abstention_fts_threshold,
        )

        return RetrievalOutcome(
            all_candidates=candidates,
            top_candidates=top_candidates,
            abstained=abstained,
            abstention_reason=abstention_reason,
            embed_ms=embed_ms,
            retrieve_ms=retrieve_ms,
            rerank_ms=rerank_ms,
            embedding_model=embedding_model,
            embedding_tokens=embedding_tokens,
            rerank_usage=rerank_usage,
        )
