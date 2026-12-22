"""Structure-aware text chunker and intact Markdown table chunker."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

import tiktoken

from multimodal_rag_service.ingestion.parsers.base import ParsedElement

ChunkModality = Literal["text", "table", "chart"]


@lru_cache(maxsize=1)
def _get_encoder() -> tiktoken.Encoding | None:
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    """Estimate token count using tiktoken `cl100k_base` with an offline deterministic fallback."""
    if not text or not text.strip():
        return 0
    encoder = _get_encoder()
    if encoder is not None:
        return max(1, len(encoder.encode(text)))
    words = re.findall(r"\S+", text)
    return max(1, round(len(words) * 1.3))


@dataclass(slots=True)
class ChunkCandidate:
    """Chunk ready for embedding and persistence into `document_chunks`."""

    modality: ChunkModality
    content: str
    page_number: int = 1
    section_heading: str | None = None
    token_count: int = 1
    raw_metadata: dict[str, Any] = field(default_factory=dict)
    image_bytes: bytes | None = None
    image_mime_type: str = "image/png"
    visual_asset_index: int | None = None


def _top_level_heading(section_heading: str | None) -> str | None:
    if not section_heading:
        return None
    return section_heading.split(" > ", 1)[0].strip()


def _split_oversized_text(text: str, *, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split a long paragraph along sentence/word boundaries respecting max_tokens."""
    if count_tokens(text) <= max_tokens:
        return [text]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks: list[str] = []
    current: list[str] = []

    def _flush_with_overlap() -> list[str]:
        joined = " ".join(current).strip()
        if joined:
            chunks.append(joined)
        if overlap_tokens <= 0:
            return []
        tail: list[str] = []
        tok_sum = 0
        for sent in reversed(current):
            s_tok = count_tokens(sent)
            if tok_sum + s_tok > overlap_tokens and tail:
                break
            tail.insert(0, sent)
            tok_sum += s_tok
        return tail

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if count_tokens(sent) > max_tokens:
            if current:
                current = _flush_with_overlap()
            # Hard split by words
            words = sent.split()
            word_buf: list[str] = []
            for word in words:
                candidate = " ".join([*word_buf, word])
                if count_tokens(candidate) > max_tokens and word_buf:
                    chunks.append(" ".join(word_buf))
                    keep_words = max(0, min(len(word_buf), overlap_tokens))
                    word_buf = [*word_buf[-keep_words:], word] if keep_words > 0 else [word]
                else:
                    word_buf.append(word)
            if word_buf:
                chunks.append(" ".join(word_buf))
            current = []
            continue

        candidate = " ".join([*current, sent])
        if count_tokens(candidate) > max_tokens and current:
            current = _flush_with_overlap()
        current.append(sent)

    if current:
        joined = " ".join(current).strip()
        if joined:
            chunks.append(joined)
    return chunks


class DocumentChunker:
    """Structure-aware chunker preserving Markdown tables intact per SPEC.md 4.3."""

    def __init__(
        self,
        *,
        target_tokens: int = 450,
        max_tokens: int = 800,
        overlap_tokens: int = 64,
        table_max_intact_tokens: int = 2000,
    ) -> None:
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.table_max_intact_tokens = table_max_intact_tokens

    def chunk_text_elements(self, elements: list[ParsedElement]) -> list[ChunkCandidate]:
        """Group text blocks into 350-600 token chunks without overlapping across top headings."""
        if not elements:
            return []

        results: list[ChunkCandidate] = []
        buffer_parts: list[str] = []
        buffer_tokens = 0
        buffer_page = elements[0].page_number
        buffer_heading = elements[0].section_heading
        buffer_meta: dict[str, Any] = dict(elements[0].metadata)
        active_top_heading = _top_level_heading(elements[0].section_heading)

        def _emit_buffer(*, carry_overlap: bool) -> None:
            nonlocal buffer_parts, buffer_tokens
            content = "\n\n".join(buffer_parts).strip()
            if content:
                results.append(
                    ChunkCandidate(
                        modality="text",
                        content=content,
                        page_number=buffer_page,
                        section_heading=buffer_heading,
                        token_count=max(1, count_tokens(content)),
                        raw_metadata=dict(buffer_meta),
                    )
                )
            if not carry_overlap or self.overlap_tokens <= 0:
                buffer_parts = []
                buffer_tokens = 0
                return

            tail_parts: list[str] = []
            tail_tokens = 0
            for part in reversed(buffer_parts):
                p_tok = count_tokens(part)
                if tail_tokens + p_tok > self.overlap_tokens and tail_parts:
                    break
                if p_tok > self.overlap_tokens and not tail_parts:
                    words = part.split()
                    approx_words = max(1, int(self.overlap_tokens * 0.75))
                    tail_slice = " ".join(words[-approx_words:])
                    tail_parts.insert(0, tail_slice)
                    tail_tokens = count_tokens(tail_slice)
                    break
                tail_parts.insert(0, part)
                tail_tokens += p_tok
            buffer_parts = tail_parts
            buffer_tokens = tail_tokens

        for elem in elements:
            text = elem.content.strip()
            if not text:
                continue

            elem_top_heading = _top_level_heading(elem.section_heading)
            # Never overlap across top-level heading transitions
            if (
                buffer_parts
                and elem_top_heading is not None
                and active_top_heading is not None
                and elem_top_heading != active_top_heading
            ):
                _emit_buffer(carry_overlap=False)
                buffer_page = elem.page_number
                buffer_heading = elem.section_heading
                buffer_meta = dict(elem.metadata)
                active_top_heading = elem_top_heading

            segments = _split_oversized_text(
                text,
                max_tokens=self.max_tokens,
                overlap_tokens=self.overlap_tokens,
            )
            for seg in segments:
                seg_tokens = count_tokens(seg)
                if buffer_parts and (buffer_tokens + seg_tokens) > self.target_tokens:
                    _emit_buffer(carry_overlap=True)
                    buffer_page = elem.page_number
                    buffer_heading = elem.section_heading or buffer_heading
                    buffer_meta = dict(elem.metadata)
                    if elem_top_heading is not None:
                        active_top_heading = elem_top_heading
                elif not buffer_parts:
                    buffer_page = elem.page_number
                    buffer_heading = elem.section_heading
                    buffer_meta = dict(elem.metadata)
                    active_top_heading = elem_top_heading

                buffer_parts.append(seg)
                buffer_tokens += seg_tokens

                if buffer_tokens >= self.max_tokens:
                    _emit_buffer(carry_overlap=True)

        if buffer_parts:
            _emit_buffer(carry_overlap=False)
        return results

    def chunk_table_element(self, elem: ParsedElement) -> list[ChunkCandidate]:
        """Keep Markdown table intact unless > `table_max_intact_tokens`, then split row-wise."""
        content = elem.content.strip()
        if not content:
            return []

        tokens = count_tokens(content)
        base_meta = dict(elem.metadata)
        if elem.bbox is not None:
            base_meta["bbox"] = elem.bbox

        if tokens <= self.table_max_intact_tokens:
            return [
                ChunkCandidate(
                    modality="table",
                    content=content,
                    page_number=elem.page_number,
                    section_heading=elem.section_heading,
                    token_count=max(1, tokens),
                    raw_metadata=base_meta,
                )
            ]

        lines = [line for line in content.splitlines() if line.strip()]
        if len(lines) < 3:
            return [
                ChunkCandidate(
                    modality="table",
                    content=content,
                    page_number=elem.page_number,
                    section_heading=elem.section_heading,
                    token_count=max(1, tokens),
                    raw_metadata=base_meta,
                )
            ]

        header_block = [lines[0], lines[1]]
        header_tokens = count_tokens("\n".join(header_block))
        data_rows = lines[2:]

        sub_chunks: list[ChunkCandidate] = []
        current_rows: list[str] = []
        current_tokens = header_tokens
        part_idx = 0

        for row in data_rows:
            row_tokens = count_tokens(row)
            if current_rows and (current_tokens + row_tokens) > self.table_max_intact_tokens:
                part_content = "\n".join([*header_block, *current_rows])
                part_meta = {**base_meta, "table_split_part": part_idx}
                sub_chunks.append(
                    ChunkCandidate(
                        modality="table",
                        content=part_content,
                        page_number=elem.page_number,
                        section_heading=elem.section_heading,
                        token_count=max(1, count_tokens(part_content)),
                        raw_metadata=part_meta,
                    )
                )
                part_idx += 1
                current_rows = [row]
                current_tokens = header_tokens + row_tokens
            else:
                current_rows.append(row)
                current_tokens += row_tokens

        if current_rows:
            part_content = "\n".join([*header_block, *current_rows])
            part_meta = {**base_meta, "table_split_part": part_idx}
            sub_chunks.append(
                ChunkCandidate(
                    modality="table",
                    content=part_content,
                    page_number=elem.page_number,
                    section_heading=elem.section_heading,
                    token_count=max(1, count_tokens(part_content)),
                    raw_metadata=part_meta,
                )
            )

        return sub_chunks
