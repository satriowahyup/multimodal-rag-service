"""Unit tests for VisualAssetFilter thresholds, blank filter, and repeated-logo dedup."""

from __future__ import annotations

from multimodal_rag_service.ingestion.parsers.base import ParsedElement
from multimodal_rag_service.ingestion.visual_filter import VisualAssetFilter
from tests.fixtures.builders import build_chart_png, build_colored_icon_png


def test_visual_filter_rejects_small_extreme_aspect_and_blank_images() -> None:
    vfilter = VisualAssetFilter(min_width_px=150, min_height_px=150)

    small_img = ParsedElement(
        modality="chart", page_number=1, image_bytes=build_colored_icon_png(149, 200)
    )
    divider_line = ParsedElement(
        modality="chart", page_number=1, image_bytes=build_colored_icon_png(500, 8)
    )
    blank_box = ParsedElement(
        modality="chart",
        page_number=1,
        image_bytes=build_colored_icon_png(300, 300, pattern=False),
    )
    corrupt_bytes = ParsedElement(modality="chart", page_number=1, image_bytes=b"not-an-image")
    valid_chart = ParsedElement(modality="chart", page_number=1, image_bytes=build_chart_png())

    accepted = vfilter.filter_elements(
        [small_img, divider_line, blank_box, corrupt_bytes, valid_chart]
    )

    assert len(accepted) == 1
    assert accepted[0].width == 640
    assert accepted[0].height == 400


def test_visual_filter_deduplicates_repeated_page_logos_and_caps_max_side() -> None:
    vfilter = VisualAssetFilter(min_width_px=150, min_height_px=150, max_side_px=800)

    logo_bytes = build_colored_icon_png(200, 200, pattern=True)
    logo_p1 = ParsedElement(modality="chart", page_number=1, image_bytes=logo_bytes)
    logo_p2 = ParsedElement(modality="chart", page_number=2, image_bytes=logo_bytes)
    oversized_chart = ParsedElement(
        modality="chart",
        page_number=3,
        image_bytes=build_chart_png(width_px=1600, height_px=1000),
    )

    accepted = vfilter.filter_elements([logo_p1, logo_p2, oversized_chart])

    assert len(accepted) == 1
    assert accepted[0].element.page_number == 3
    assert max(accepted[0].width, accepted[0].height) == 800
