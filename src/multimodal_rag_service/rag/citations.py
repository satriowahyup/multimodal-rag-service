"""Visual-grounded prompt assembly and strict inline `[1]..[N]` citation validation."""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping, Sequence

from multimodal_rag_service.db.repositories import RetrievedCandidate
from multimodal_rag_service.logging import get_logger
from multimodal_rag_service.providers.base import (
    ContentPart,
    ImagePart,
    MultimodalMessage,
    TextPart,
)
from multimodal_rag_service.rag.budget import AttachedChartImage
from multimodal_rag_service.schemas.query import CitationDTO

logger = get_logger(__name__)

_CITATION_RE = re.compile(r"\[(\d+)\]")

GROUNDED_SYSTEM_PROMPT = (
    "You are an enterprise multimodal document intelligence assistant. "
    "Answer the user's question strictly and exclusively using the numbered sources [1]..[N] "
    "provided below. Every factual or numeric claim MUST end with inline numeric citations "
    "such as [1] or [1][2]. "
    "When a source has an attached original chart image, read exact axis labels, legends, "
    "and numeric values directly from the image pixels, and prioritize visual readings if there "
    "is any minor discrepancy with the caption text. "
    "Never invent data, extrapolate beyond the evidence, or cite source numbers outside [1]..[N]. "
    "If the sources do not contain enough evidence to answer, state that clearly."
)


def build_grounded_messages(
    query: str,
    selected_chunks: Sequence[RetrievedCandidate],
    attached_images: Mapping[uuid.UUID, AttachedChartImage] | None = None,
) -> list[MultimodalMessage]:
    """Assemble multimodal prompt interleaving labeled text/table/chart metadata with raw PNGs."""
    images = attached_images or {}
    user_parts: list[ContentPart] = [
        TextPart(f"User Question: {query}\n\nGrounded Evidence Sources:\n")
    ]

    for idx, chunk in enumerate(selected_chunks, start=1):
        heading_part = f" | Section: {chunk.section_heading}" if chunk.section_heading else ""
        page_label = chunk.page_number if chunk.page_number is not None else "N/A"
        header = (
            f"[Source {idx} | File: {chunk.filename} | Page: {page_label} "
            f"| Type: {chunk.modality}{heading_part}]\n"
        )
        user_parts.append(TextPart(f"{header}{chunk.content}\n"))

        attached = images.get(chunk.chunk_id)
        if attached is not None:
            user_parts.append(
                TextPart(
                    f"[Original visual crop attached for Source {idx}: "
                    "verify exact values directly from image]"
                )
            )
            user_parts.append(ImagePart(data=attached.data, mime_type=attached.mime_type))

    user_parts.append(
        TextPart(
            "\nRespond clearly in the user's language with inline citations [1]..[N] "
            "bound to the supporting sources."
        )
    )

    return [
        MultimodalMessage.text("system", GROUNDED_SYSTEM_PROMPT),
        MultimodalMessage.multimodal("user", user_parts),
    ]


def build_source_preview(chunk: RetrievedCandidate, *, citation_index: int) -> CitationDTO:
    """Convert a retrieved chunk into a CitationDTO with a clean <= 300-char excerpt."""
    excerpt = " ".join(chunk.content.split())
    if len(excerpt) > 300:
        excerpt = excerpt[:297].rstrip() + "..."
    return CitationDTO(
        citation_index=citation_index,
        document_id=chunk.document_id,
        filename=chunk.filename,
        chunk_id=chunk.chunk_id,
        page_number=chunk.page_number,
        modality=chunk.modality,  # type: ignore[arg-type]
        section_heading=chunk.section_heading,
        excerpt=excerpt,
        image_url=chunk.image_url,
    )


def extract_and_bind_citations(
    answer_text: str,
    selected_chunks: Sequence[RetrievedCandidate],
) -> tuple[list[CitationDTO], list[int]]:
    """Parse `[n]` markers, drop out-of-range hallucinations, and bind valid citations."""
    max_index = len(selected_chunks)
    valid_indices: set[int] = set()
    invalid_indices: list[int] = []

    for match in _CITATION_RE.finditer(answer_text):
        idx = int(match.group(1))
        if 1 <= idx <= max_index:
            valid_indices.add(idx)
        else:
            invalid_indices.append(idx)

    if invalid_indices:
        logger.warning(
            "hallucinated_citation_indices_ignored",
            invalid_indices=invalid_indices,
            max_valid_index=max_index,
        )

    bound = [
        build_source_preview(selected_chunks[idx - 1], citation_index=idx)
        for idx in sorted(valid_indices)
    ]
    return bound, invalid_indices
