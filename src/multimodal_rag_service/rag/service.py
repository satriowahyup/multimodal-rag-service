"""End-to-end Visual Grounded RAG Query & SSE Streaming orchestrator."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from multimodal_rag_service.config import Settings
from multimodal_rag_service.db.repositories import (
    QueryLogRepository,
    RetrievalRepository,
    RetrievedCandidate,
)
from multimodal_rag_service.exceptions import ProviderError
from multimodal_rag_service.logging import get_logger
from multimodal_rag_service.providers.base import (
    BaseEmbeddingProvider,
    BaseLLMProvider,
    GenerationConfig,
    TokenUsage,
)
from multimodal_rag_service.providers.factory import (
    create_embedding_provider,
    create_llm_provider,
)
from multimodal_rag_service.providers.pricing import estimate_total_cost_usd
from multimodal_rag_service.rag.budget import BudgetApplicationResult, TokenBudgetGuard
from multimodal_rag_service.rag.citations import (
    build_grounded_messages,
    build_source_preview,
    extract_and_bind_citations,
)
from multimodal_rag_service.rag.reranker import BaseReranker, LLMReranker, NoOpReranker
from multimodal_rag_service.rag.retriever import (
    DEFAULT_ABSTENTION_MESSAGE,
    HybridRetriever,
    RetrievalOutcome,
)
from multimodal_rag_service.schemas.query import (
    QueryRequest,
    QueryResponse,
    RetrievalCandidateDebugDTO,
    RetrievalDebugDTO,
    TimingsDTO,
    UsageDTO,
)
from multimodal_rag_service.storage.base import StorageBackend

logger = get_logger(__name__)


def _build_retrieval_debug(
    *,
    retrieval_mode: str,
    all_candidates: list[RetrievedCandidate],
    budget_result: BudgetApplicationResult | None,
) -> RetrievalDebugDTO:
    candidate_dtos = [
        RetrievalCandidateDebugDTO(
            chunk_id=c.chunk_id,
            document_id=c.document_id,
            filename=c.filename,
            page_number=c.page_number,
            modality=c.modality,  # type: ignore[arg-type]
            section_heading=c.section_heading,
            vector_rank=c.vector_rank,
            vector_score=c.vector_score,
            fts_rank=c.fts_rank,
            fts_score=c.fts_score,
            rrf_score=c.rrf_score,
            rerank_score=c.rerank_score,
            selected=c.selected,
            dropped_by_budget=c.dropped_by_budget,
            image_attached=c.image_attached,
            image_url=c.image_url,
        )
        for c in all_candidates
    ]
    return RetrievalDebugDTO(
        retrieval_mode=retrieval_mode,  # type: ignore[arg-type]
        candidates_considered=len(all_candidates),
        chunks_selected=len(budget_result.selected_chunks) if budget_result else 0,
        images_attached=len(budget_result.attached_images) if budget_result else 0,
        candidates=candidate_dtos,
    )


class RAGQueryService:
    """Coordinates retrieval, abstention, budget guard, visual grounding, and query logging."""

    def __init__(
        self,
        *,
        settings: Settings,
        session: AsyncSession,
        storage: StorageBackend,
        embedder_factory: Callable[[], BaseEmbeddingProvider] | None = None,
        llm_factory: Callable[[str | None, str | None], BaseLLMProvider] | None = None,
        reranker_factory: Callable[[str | None], BaseReranker] | None = None,
        attach_images: bool = True,
    ) -> None:
        self._settings = settings
        self._session = session
        self._storage = storage
        self._embedder_factory = embedder_factory
        self._llm_factory = llm_factory
        self._reranker_factory = reranker_factory
        self._attach_images = attach_images
        self._retrieval_repo = RetrievalRepository(session)
        self._query_log_repo = QueryLogRepository(session)
        self._budget_guard = TokenBudgetGuard(
            max_context_tokens=settings.max_context_tokens,
            max_attached_images=settings.max_attached_images,
            max_inline_image_bytes=settings.max_inline_image_bytes,
        )

    def _create_embedder(self) -> BaseEmbeddingProvider:
        if self._embedder_factory is not None:
            return self._embedder_factory()
        return create_embedding_provider(self._settings)

    def _create_llm(self, provider: str | None, model: str | None) -> BaseLLMProvider:
        if self._llm_factory is not None:
            return self._llm_factory(provider, model)
        return create_llm_provider(self._settings, provider=provider, model=model)

    def _create_reranker(
        self,
        *,
        retrieval_mode: str,
        provider_override: str | None,
    ) -> tuple[BaseReranker, BaseLLMProvider | None]:
        if retrieval_mode != "hybrid_rerank":
            return NoOpReranker(), None
        if self._reranker_factory is not None:
            return self._reranker_factory(provider_override), None
        rerank_llm = self._create_llm(provider_override, self._settings.rerank_model)
        return LLMReranker(rerank_llm), rerank_llm

    async def _run_retrieval_and_budget(
        self,
        *,
        tenant_id: str,
        payload: QueryRequest,
    ) -> tuple[RetrievalOutcome, BudgetApplicationResult | None]:
        embedder: BaseEmbeddingProvider | None = None
        rerank_llm: BaseLLMProvider | None = None
        try:
            if payload.retrieval_mode != "fts_only":
                embedder = self._create_embedder()
            reranker, rerank_llm = self._create_reranker(
                retrieval_mode=payload.retrieval_mode,
                provider_override=payload.provider,
            )
            retriever = HybridRetriever(
                settings=self._settings,
                repository=self._retrieval_repo,
                embedder=embedder,
                reranker=reranker,
            )
            outcome = await retriever.retrieve(
                tenant_id=tenant_id,
                query=payload.query,
                retrieval_mode=payload.retrieval_mode,
                document_ids=payload.document_ids,
                modalities=list(payload.modalities) if payload.modalities else None,
                top_k=payload.top_k,
                top_n=payload.top_n,
            )
        finally:
            if embedder is not None:
                await embedder.aclose()
            if rerank_llm is not None:
                await rerank_llm.aclose()

        if outcome.abstained:
            for cand in outcome.all_candidates:
                cand.selected = False
            return outcome, None

        should_attach = self._attach_images and payload.retrieval_mode == "hybrid_rerank"
        budget_res = await self._budget_guard.apply(
            outcome.top_candidates,
            storage=self._storage,
            attach_images=should_attach,
        )
        return outcome, budget_res

    def _build_usage_and_cost(
        self,
        *,
        outcome: RetrievalOutcome,
        gen_usage: TokenUsage,
        gen_model: str,
        abstained: bool,
    ) -> UsageDTO:
        input_tokens = outcome.rerank_usage.input_tokens + gen_usage.input_tokens
        output_tokens = outcome.rerank_usage.output_tokens + gen_usage.output_tokens
        emb_tokens = outcome.embedding_tokens

        rerank_cost = estimate_total_cost_usd(
            generation_model=self._settings.rerank_model
            if outcome.rerank_usage.total_tokens > 0
            else None,
            embedding_model=outcome.embedding_model,
            input_tokens=outcome.rerank_usage.input_tokens,
            output_tokens=outcome.rerank_usage.output_tokens,
            embedding_tokens=emb_tokens,
        )
        gen_cost = (
            0.0
            if abstained
            else estimate_total_cost_usd(
                generation_model=gen_model,
                input_tokens=gen_usage.input_tokens,
                output_tokens=gen_usage.output_tokens,
            )
        )
        total_cost = round(rerank_cost + gen_cost, 8)
        return UsageDTO(
            embedding_tokens=emb_tokens,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=emb_tokens + input_tokens + output_tokens,
            estimated_cost_usd=total_cost,
        )

    async def _persist_log(
        self,
        *,
        tenant_id: str,
        request_id: str | None,
        payload: QueryRequest,
        provider_name: str,
        model_name: str,
        abstained: bool,
        timings: TimingsDTO,
        usage: UsageDTO,
    ) -> None:
        try:
            await self._query_log_repo.create_log(
                tenant_id=tenant_id,
                request_id=request_id,
                query=payload.query,
                retrieval_mode=payload.retrieval_mode,
                provider=provider_name,
                model=model_name,
                abstained=abstained,
                timings_ms=timings.model_dump(),
                usage=usage.model_dump(),
                cost_usd=usage.estimated_cost_usd,
            )
        except Exception:
            logger.warning("query_log_persist_failed", request_id=request_id, exc_info=True)

    async def query(
        self,
        *,
        tenant_id: str,
        payload: QueryRequest,
        request_id: str | None = None,
    ) -> QueryResponse:
        """Run full synchronous RAG query with Visual Grounding and Abstention Guard."""
        t_start = time.perf_counter()
        outcome, budget_res = await self._run_retrieval_and_budget(
            tenant_id=tenant_id,
            payload=payload,
        )
        provider_name = payload.provider or self._settings.llm_provider
        model_name = payload.model or self._settings.llm_model

        retrieval_debug = (
            _build_retrieval_debug(
                retrieval_mode=payload.retrieval_mode,
                all_candidates=outcome.all_candidates,
                budget_result=budget_res,
            )
            if payload.include_debug
            else None
        )

        if outcome.abstained or budget_res is None or not budget_res.selected_chunks:
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            timings = TimingsDTO(
                embed_ms=outcome.embed_ms,
                retrieve_ms=outcome.retrieve_ms,
                rerank_ms=outcome.rerank_ms,
                ttft_ms=0.0,
                generate_ms=0.0,
                total_ms=total_ms,
            )
            usage = self._build_usage_and_cost(
                outcome=outcome,
                gen_usage=TokenUsage(),
                gen_model=model_name,
                abstained=True,
            )
            await self._persist_log(
                tenant_id=tenant_id,
                request_id=request_id,
                payload=payload,
                provider_name=provider_name,
                model_name=model_name,
                abstained=True,
                timings=timings,
                usage=usage,
            )
            return QueryResponse(
                request_id=request_id,
                answer=DEFAULT_ABSTENTION_MESSAGE,
                abstained=True,
                abstention_reason=outcome.abstention_reason,
                citations=[],
                usage=usage,
                timings_ms=timings,
                retrieval_debug=retrieval_debug,
            )

        messages = build_grounded_messages(
            payload.query,
            budget_res.selected_chunks,
            budget_res.attached_images,
        )
        llm = self._create_llm(payload.provider, payload.model)
        try:
            t_gen = time.perf_counter()
            gen_result = await llm.generate(
                messages,
                config=GenerationConfig(temperature=0.0, max_output_tokens=2048),
            )
            gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
            provider_name = llm.provider_name
            model_name = llm.model_name
        finally:
            await llm.aclose()

        citations, _invalid = extract_and_bind_citations(
            gen_result.text,
            budget_res.selected_chunks,
        )
        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        timings = TimingsDTO(
            embed_ms=outcome.embed_ms,
            retrieve_ms=outcome.retrieve_ms,
            rerank_ms=outcome.rerank_ms,
            ttft_ms=gen_ms,
            generate_ms=gen_ms,
            total_ms=total_ms,
        )
        usage = self._build_usage_and_cost(
            outcome=outcome,
            gen_usage=gen_result.usage,
            gen_model=model_name,
            abstained=False,
        )
        await self._persist_log(
            tenant_id=tenant_id,
            request_id=request_id,
            payload=payload,
            provider_name=provider_name,
            model_name=model_name,
            abstained=False,
            timings=timings,
            usage=usage,
        )
        return QueryResponse(
            request_id=request_id,
            answer=gen_result.text,
            abstained=False,
            abstention_reason=None,
            citations=citations,
            usage=usage,
            timings_ms=timings,
            retrieval_debug=retrieval_debug,
        )

    async def stream_query(
        self,
        *,
        tenant_id: str,
        payload: QueryRequest,
        request_id: str | None = None,
    ) -> AsyncIterator[tuple[str, dict[str, Any]]]:
        """Yield ordered SSE events: `retrieval -> token+ -> citations -> done` (or `error`)."""
        t_start = time.perf_counter()
        provider_name = payload.provider or self._settings.llm_provider
        model_name = payload.model or self._settings.llm_model

        try:
            outcome, budget_res = await self._run_retrieval_and_budget(
                tenant_id=tenant_id,
                payload=payload,
            )
            retrieval_debug = _build_retrieval_debug(
                retrieval_mode=payload.retrieval_mode,
                all_candidates=outcome.all_candidates,
                budget_result=budget_res,
            )
            selected_chunks = budget_res.selected_chunks if budget_res else []
            sources = [
                build_source_preview(chunk, citation_index=idx).model_dump(mode="json")
                for idx, chunk in enumerate(selected_chunks, start=1)
            ]

            yield (
                "retrieval",
                {
                    "retrieval_debug": (
                        retrieval_debug.model_dump(mode="json") if payload.include_debug else None
                    ),
                    "sources": sources,
                },
            )

            if outcome.abstained or budget_res is None or not selected_chunks:
                yield ("token", {"delta": DEFAULT_ABSTENTION_MESSAGE})
                yield ("citations", {"citations": []})
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                timings = TimingsDTO(
                    embed_ms=outcome.embed_ms,
                    retrieve_ms=outcome.retrieve_ms,
                    rerank_ms=outcome.rerank_ms,
                    ttft_ms=0.0,
                    generate_ms=0.0,
                    total_ms=total_ms,
                )
                usage = self._build_usage_and_cost(
                    outcome=outcome,
                    gen_usage=TokenUsage(),
                    gen_model=model_name,
                    abstained=True,
                )
                await self._persist_log(
                    tenant_id=tenant_id,
                    request_id=request_id,
                    payload=payload,
                    provider_name=provider_name,
                    model_name=model_name,
                    abstained=True,
                    timings=timings,
                    usage=usage,
                )
                yield (
                    "done",
                    {
                        "request_id": request_id,
                        "abstained": True,
                        "abstention_reason": outcome.abstention_reason,
                        "usage": usage.model_dump(mode="json"),
                        "timings_ms": timings.model_dump(mode="json"),
                    },
                )
                return

            messages = build_grounded_messages(
                payload.query,
                selected_chunks,
                budget_res.attached_images,
            )
            llm = self._create_llm(payload.provider, payload.model)
            answer_chunks: list[str] = []
            gen_usage = TokenUsage()
            ttft_ms = 0.0
            t_gen = time.perf_counter()

            try:
                provider_name = llm.provider_name
                model_name = llm.model_name
                async for chunk in llm.stream(
                    messages,
                    config=GenerationConfig(temperature=0.0, max_output_tokens=2048),
                ):
                    if chunk.delta:
                        if not answer_chunks:
                            ttft_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
                        answer_chunks.append(chunk.delta)
                        yield ("token", {"delta": chunk.delta})
                    if chunk.done and chunk.usage is not None:
                        gen_usage = chunk.usage
            finally:
                await llm.aclose()

            gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
            full_answer = "".join(answer_chunks)
            citations, _invalid = extract_and_bind_citations(full_answer, selected_chunks)

            yield (
                "citations",
                {"citations": [c.model_dump(mode="json") for c in citations]},
            )

            total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            timings = TimingsDTO(
                embed_ms=outcome.embed_ms,
                retrieve_ms=outcome.retrieve_ms,
                rerank_ms=outcome.rerank_ms,
                ttft_ms=ttft_ms,
                generate_ms=gen_ms,
                total_ms=total_ms,
            )
            usage = self._build_usage_and_cost(
                outcome=outcome,
                gen_usage=gen_usage,
                gen_model=model_name,
                abstained=False,
            )
            await self._persist_log(
                tenant_id=tenant_id,
                request_id=request_id,
                payload=payload,
                provider_name=provider_name,
                model_name=model_name,
                abstained=False,
                timings=timings,
                usage=usage,
            )
            yield (
                "done",
                {
                    "request_id": request_id,
                    "abstained": False,
                    "abstention_reason": None,
                    "usage": usage.model_dump(mode="json"),
                    "timings_ms": timings.model_dump(mode="json"),
                },
            )
        except ProviderError as exc:
            yield (
                "error",
                {
                    "code": exc.code.upper(),
                    "message": exc.message,
                    "retryable": exc.retryable,
                    "request_id": request_id,
                },
            )
        except Exception as exc:
            logger.exception("sse_stream_unhandled_error", request_id=request_id)
            yield (
                "error",
                {
                    "code": "STREAM_INTERNAL_ERROR",
                    "message": str(exc),
                    "retryable": False,
                    "request_id": request_id,
                },
            )
