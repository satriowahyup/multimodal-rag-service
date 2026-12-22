"""1x VLM structured chart captioning and Zero-GPU Scanned-Page VLM Fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from multimodal_rag_service.ingestion.parsers.base import ParsedElement
from multimodal_rag_service.ingestion.parsers.markdown import MarkdownParser
from multimodal_rag_service.providers.base import (
    BaseLLMProvider,
    GenerationConfig,
    ImagePart,
    MultimodalMessage,
    TextPart,
    TokenUsage,
)

CHART_CAPTION_SYSTEM_PROMPT = (
    "You are an enterprise document intelligence vision analyst. "
    "Analyze the provided chart, graph, or diagram and return ONLY a valid JSON object "
    "with these exact keys: "
    "`chart_type` (string), `title` (string), `subtitle` (string), "
    "`axes_and_units` (string), `data_points` (array of strings preserving exact numeric values "
    "and labels), and `key_trends` (string summarizing analytical takeaways rich in keywords). "
    "Do not hallucinate values not visible in the image."
)

SCANNED_PAGE_SYSTEM_PROMPT = (
    "You are an enterprise document transcription vision model. "
    "Transcribe ALL visible content from this scanned document page into clean GitHub-Flavored "
    "Markdown. Preserve headings (#, ##), paragraphs, exact numeric values, and format every "
    "table as an intact GFM Markdown pipe table (`| col | ... |`). "
    "Output ONLY the Markdown transcription without wrapper commentary."
)

_CODE_FENCE_RE = re.compile(r"^```(?:json|markdown|md)?\s*\n(.*?)\n```$", re.DOTALL)


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    match = _CODE_FENCE_RE.match(stripped)
    return match.group(1).strip() if match else stripped


def format_structured_caption(data: dict[str, Any]) -> str:
    """Render structured chart JSON into clean FTS-friendly text."""
    chart_type = str(data.get("chart_type") or "Visual Chart").strip()
    title = str(data.get("title") or "Untitled").strip()
    subtitle = str(data.get("subtitle") or "").strip()
    axes = str(data.get("axes_and_units") or "").strip()
    raw_points = data.get("data_points") or []
    if isinstance(raw_points, list):
        points_str = "; ".join(str(p).strip() for p in raw_points if str(p).strip())
    else:
        points_str = str(raw_points).strip()
    trends = str(data.get("key_trends") or "").strip()

    lines = [f"Chart Type: {chart_type} | Title: {title}"]
    if subtitle:
        lines.append(f"Subtitle: {subtitle}")
    if axes:
        lines.append(f"Axes & Units: {axes}")
    if points_str:
        lines.append(f"Data Points: {points_str}")
    if trends:
        lines.append(f"Key Trends: {trends}")
    return "\n".join(lines)


@dataclass(slots=True)
class ChartCaptionResult:
    """Structured VLM caption output + token usage."""

    caption_text: str
    structured_json: dict[str, Any]
    usage: TokenUsage = field(default_factory=TokenUsage)


@dataclass(slots=True)
class ScannedPageExtractionResult:
    """Extracted Markdown text/table elements from scanned PDF pages + cost-cap telemetry."""

    elements: list[ParsedElement] = field(default_factory=list)
    pages_processed: int = 0
    pages_truncated: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)


class VisualCaptioner:
    """Performs 1x chart captioning and Zero-GPU Scanned-Page VLM Fallback."""

    def __init__(
        self,
        llm_provider: BaseLLMProvider,
        *,
        max_scanned_pages_per_doc: int = 15,
    ) -> None:
        self._llm = llm_provider
        self._max_scanned_pages = max_scanned_pages_per_doc
        self._md_parser = MarkdownParser()

    async def caption_chart(
        self,
        image_bytes: bytes,
        *,
        mime_type: str = "image/png",
        section_heading: str | None = None,
        page_number: int = 1,
    ) -> ChartCaptionResult:
        """Call VLM once at ingestion time to extract structured chart metadata and FTS text."""
        context_hint = f"Page {page_number}"
        if section_heading:
            context_hint += f" | Section: {section_heading}"

        messages = [
            MultimodalMessage.text("system", CHART_CAPTION_SYSTEM_PROMPT),
            MultimodalMessage.multimodal(
                "user",
                [
                    TextPart(f"Extract structured chart data ({context_hint})."),
                    ImagePart(data=image_bytes, mime_type=mime_type),
                ],
            ),
        ]
        result = await self._llm.generate(
            messages,
            config=GenerationConfig(
                temperature=0.0,
                max_output_tokens=1024,
                response_mime_type="application/json",
            ),
        )
        cleaned = _strip_code_fence(result.text)
        try:
            parsed = json.loads(cleaned)
            if not isinstance(parsed, dict):
                raise ValueError("Expected JSON object.")
            caption_text = format_structured_caption(parsed)
        except (json.JSONDecodeError, ValueError):
            parsed = {
                "chart_type": "unknown",
                "title": section_heading or f"Figure on page {page_number}",
                "subtitle": "",
                "axes_and_units": "",
                "data_points": [],
                "key_trends": cleaned or "Visual chart extracted from document.",
            }
            caption_text = cleaned or format_structured_caption(parsed)

        return ChartCaptionResult(
            caption_text=caption_text,
            structured_json=parsed,
            usage=result.usage,
        )

    async def extract_scanned_pages(
        self,
        scanned_elements: list[ParsedElement],
        *,
        filename: str,
    ) -> ScannedPageExtractionResult:
        """Transcribe scanned PDF pages via VLM up to `max_scanned_pages_per_doc`."""
        total_scanned = len(scanned_elements)
        if total_scanned == 0:
            return ScannedPageExtractionResult()

        allowed = scanned_elements[: self._max_scanned_pages]
        truncated = max(0, total_scanned - len(allowed))

        extracted_elements: list[ParsedElement] = []
        total_in = 0
        total_out = 0

        for elem in allowed:
            if not elem.image_bytes:
                continue
            messages = [
                MultimodalMessage.text("system", SCANNED_PAGE_SYSTEM_PROMPT),
                MultimodalMessage.multimodal(
                    "user",
                    [
                        TextPart(f"Transcribe scanned page {elem.page_number} of {filename}."),
                        ImagePart(data=elem.image_bytes, mime_type=elem.image_mime_type),
                    ],
                ),
            ]
            gen = await self._llm.generate(
                messages,
                config=GenerationConfig(temperature=0.0, max_output_tokens=2048),
            )
            total_in += gen.usage.input_tokens
            total_out += gen.usage.output_tokens

            markdown_text = _strip_code_fence(gen.text)
            if not markdown_text:
                continue

            parsed_md = self._md_parser.parse(markdown_text.encode("utf-8"), f"{filename}.md")
            for sub in parsed_md.elements:
                sub.page_number = elem.page_number
                if not sub.section_heading and elem.section_heading:
                    sub.section_heading = elem.section_heading
                sub.metadata = {**sub.metadata, "source": "vlm_scanned_page"}
                extracted_elements.append(sub)

        return ScannedPageExtractionResult(
            elements=extracted_elements,
            pages_processed=len(allowed),
            pages_truncated=truncated,
            usage=TokenUsage(input_tokens=total_in, output_tokens=total_out),
        )
