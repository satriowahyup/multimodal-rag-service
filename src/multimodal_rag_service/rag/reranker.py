"""Stage-2 relevance rerankers: BaseReranker, NoOpReranker, and batched JSON LLMReranker."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence

from multimodal_rag_service.db.repositories import RetrievedCandidate
from multimodal_rag_service.logging import get_logger
from multimodal_rag_service.providers.base import (
    BaseLLMProvider,
    GenerationConfig,
    MultimodalMessage,
    TokenUsage,
)

logger = get_logger(__name__)

_RERANK_SYSTEM_PROMPT = (
    "You are a precision search relevance scorer for an enterprise multimodal RAG system. "
    "Given a user query and numbered candidate passages (text, Markdown tables, chart captions), "
    "score EACH candidate's relevance to answering the query on a strict continuous scale "
    "from 0.0 (completely irrelevant) to 1.0 (directly answers or provides exact evidence). "
    'Return ONLY a valid JSON object: {"scores": [{"index": 0, "score": 0.92}, ...]}.'
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n(.*?)\n```$", re.DOTALL)


class BaseReranker(ABC):
    """Abstract Stage-2 reranker selecting Top-N candidates from Stage-1 Top-K."""

    @abstractmethod
    async def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedCandidate],
        *,
        top_n: int = 5,
    ) -> tuple[list[RetrievedCandidate], TokenUsage]:
        """Score and return candidates ordered by descending relevance."""


class NoOpReranker(BaseReranker):
    """Pass-through reranker preserving Stage-1 Hybrid/Vector/FTS order."""

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedCandidate],
        *,
        top_n: int = 5,
    ) -> tuple[list[RetrievedCandidate], TokenUsage]:
        _ = query
        ordered = list(candidates)
        for idx, cand in enumerate(ordered):
            cand.selected = idx < top_n
        return ordered[:top_n], TokenUsage()


class LLMReranker(BaseReranker):
    """Zero-GPU batched structured-JSON reranker using a fast LLM model."""

    def __init__(
        self, llm_provider: BaseLLMProvider, *, max_chars_per_candidate: int = 900
    ) -> None:
        self._llm = llm_provider
        self._max_chars = max_chars_per_candidate

    async def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedCandidate],
        *,
        top_n: int = 5,
    ) -> tuple[list[RetrievedCandidate], TokenUsage]:
        cand_list = list(candidates)
        if not cand_list:
            return [], TokenUsage()

        lines = [f"Query: {query}", "", "Candidates:"]
        for idx, cand in enumerate(cand_list):
            snippet = cand.content[: self._max_chars].replace("\n", " ")
            lines.append(
                f"[{idx}] (modality={cand.modality}, file={cand.filename}, "
                f"page={cand.page_number}) {snippet}"
            )

        messages = [
            MultimodalMessage.text("system", _RERANK_SYSTEM_PROMPT),
            MultimodalMessage.text("user", "\n".join(lines)),
        ]
        result = await self._llm.generate(
            messages,
            config=GenerationConfig(
                temperature=0.0,
                max_output_tokens=1024,
                response_mime_type="application/json",
            ),
        )

        score_map = self._parse_scores(result.text, len(cand_list))
        for idx, cand in enumerate(cand_list):
            if idx in score_map:
                cand.rerank_score = round(score_map[idx], 4)
            else:
                # Fallback heuristic derived from Stage-1 vector/RRF signal if omitted by model
                cand.rerank_score = round(max(0.0, min(1.0, cand.vector_score or 0.0)), 4)

        cand_list.sort(
            key=lambda c: (
                c.rerank_score if c.rerank_score is not None else -1.0,
                c.rrf_score,
            ),
            reverse=True,
        )
        for idx, cand in enumerate(cand_list):
            cand.selected = idx < top_n
        return cand_list[:top_n], result.usage

    @staticmethod
    def _parse_scores(raw_text: str, candidate_count: int) -> dict[int, float]:
        stripped = raw_text.strip()
        match = _CODE_FENCE_RE.match(stripped)
        if match:
            stripped = match.group(1).strip()
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            logger.warning("reranker_json_parse_failed", preview=stripped[:200])
            return {}

        items = payload.get("scores") if isinstance(payload, dict) else payload
        if not isinstance(items, list):
            return {}

        parsed: dict[int, float] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            raw_idx = item.get("index")
            raw_score = item.get("score")
            if isinstance(raw_idx, int) and 0 <= raw_idx < candidate_count:
                try:
                    score = float(raw_score)
                except (TypeError, ValueError):
                    continue
                parsed[raw_idx] = max(0.0, min(1.0, score))
        return parsed
