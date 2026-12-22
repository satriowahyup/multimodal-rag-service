"""Token Budget Guard (6,000 text tokens + max 3 chart images + 15 MB inline cap)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field

from multimodal_rag_service.db.repositories import RetrievedCandidate
from multimodal_rag_service.ingestion.chunker import count_tokens
from multimodal_rag_service.logging import get_logger
from multimodal_rag_service.storage.base import StorageBackend

logger = get_logger(__name__)


@dataclass(slots=True)
class AttachedChartImage:
    """Raw PNG/JPEG crop loaded from StorageBackend for Visual Grounded Generation."""

    chunk_id: uuid.UUID
    asset_id: uuid.UUID
    data: bytes
    mime_type: str = "image/png"


@dataclass(slots=True)
class BudgetApplicationResult:
    """Selected context chunks and bounded visual image attachments."""

    selected_chunks: list[RetrievedCandidate] = field(default_factory=list)
    attached_images: dict[uuid.UUID, AttachedChartImage] = field(default_factory=dict)
    total_context_tokens: int = 0
    total_image_bytes: int = 0
    dropped_count: int = 0


def _truncate_text_to_tokens(text: str, max_tokens: int) -> str:
    if count_tokens(text) <= max_tokens:
        return text
    words = text.split()
    lo, hi = 1, len(words)
    best = words[0] if words else text[: max_tokens * 3]
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = " ".join(words[:mid])
        if count_tokens(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


class TokenBudgetGuard:
    """Enforces text context token budget and multimodal image attachment limits."""

    def __init__(
        self,
        *,
        max_context_tokens: int = 6000,
        max_attached_images: int = 3,
        max_inline_image_bytes: int = 15 * 1024 * 1024,
    ) -> None:
        self.max_context_tokens = max_context_tokens
        self.max_attached_images = max_attached_images
        self.max_inline_image_bytes = max_inline_image_bytes

    async def apply(
        self,
        ranked_candidates: Sequence[RetrievedCandidate],
        *,
        storage: StorageBackend | None = None,
        attach_images: bool = True,
    ) -> BudgetApplicationResult:
        """Select chunks fitting within token budget and load up to `max_attached_images` crops."""
        result = BudgetApplicationResult()

        for rank_idx, cand in enumerate(ranked_candidates):
            chunk_tokens = cand.token_count if cand.token_count > 0 else count_tokens(cand.content)

            if rank_idx == 0 and chunk_tokens > self.max_context_tokens:
                cand.content = _truncate_text_to_tokens(cand.content, self.max_context_tokens)
                chunk_tokens = max(1, count_tokens(cand.content))
                cand.token_count = chunk_tokens
            elif result.total_context_tokens + chunk_tokens > self.max_context_tokens:
                cand.selected = False
                cand.dropped_by_budget = True
                cand.image_attached = False
                result.dropped_count += 1
                continue

            cand.selected = True
            cand.dropped_by_budget = False
            result.selected_chunks.append(cand)
            result.total_context_tokens += chunk_tokens

            # Attach original PNG crop for chart chunks within visual budget
            if (
                attach_images
                and storage is not None
                and cand.modality == "chart"
                and cand.asset_id is not None
                and cand.asset_storage_key is not None
                and len(result.attached_images) < self.max_attached_images
            ):
                try:
                    img_bytes = await storage.get(cand.asset_storage_key)
                except Exception:
                    logger.warning(
                        "visual_grounding_asset_load_failed",
                        chunk_id=str(cand.chunk_id),
                        asset_id=str(cand.asset_id),
                    )
                    continue

                if result.total_image_bytes + len(img_bytes) <= self.max_inline_image_bytes:
                    result.attached_images[cand.chunk_id] = AttachedChartImage(
                        chunk_id=cand.chunk_id,
                        asset_id=cand.asset_id,
                        data=img_bytes,
                        mime_type=cand.asset_mime_type or "image/png",
                    )
                    result.total_image_bytes += len(img_bytes)
                    cand.image_attached = True
                else:
                    cand.image_attached = False
            else:
                cand.image_attached = False

        return result
