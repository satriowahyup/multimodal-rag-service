"""Visual noise filtering, repeated-logo deduplication, and PNG standardization."""

from __future__ import annotations

import hashlib
import io
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from PIL import Image, UnidentifiedImageError

from multimodal_rag_service.ingestion.parsers.base import ParsedElement


@dataclass(frozen=True, slots=True)
class FilteredVisualAsset:
    """Standardized chart/diagram PNG asset that passed all visual quality gates."""

    element: ParsedElement
    png_bytes: bytes
    width: int
    height: int
    sha256_hash: str
    mime_type: str = "image/png"


class VisualAssetFilter:
    """Reject icons, dividers, blank crops, and repeated page logos per SPEC.md 4.2."""

    def __init__(
        self,
        *,
        min_width_px: int = 150,
        min_height_px: int = 150,
        min_aspect_ratio: float = 0.1,
        max_aspect_ratio: float = 10.0,
        min_color_stddev: float = 3.0,
        max_side_px: int = 1600,
    ) -> None:
        self.min_width_px = min_width_px
        self.min_height_px = min_height_px
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.min_color_stddev = min_color_stddev
        self.max_side_px = max_side_px

    def _standardize_and_validate(self, raw_bytes: bytes) -> tuple[bytes, int, int, str] | None:
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                width, height = img.size
                if width < self.min_width_px or height < self.min_height_px:
                    return None

                ratio = width / float(height)
                if ratio < self.min_aspect_ratio or ratio > self.max_aspect_ratio:
                    return None

                rgb = img.convert("RGB")
                pixels = np.asarray(rgb, dtype=np.float32)
                if float(np.std(pixels)) < self.min_color_stddev:
                    return None

                if max(width, height) > self.max_side_px:
                    scale = self.max_side_px / float(max(width, height))
                    new_w = max(self.min_width_px, round(width * scale))
                    new_h = max(self.min_height_px, round(height * scale))
                    rgb = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
                    width, height = rgb.size

                buffer = io.BytesIO()
                rgb.save(buffer, format="PNG", optimize=True)
                png_bytes = buffer.getvalue()
                digest = hashlib.sha256(png_bytes).hexdigest()
                return png_bytes, width, height, digest
        except (UnidentifiedImageError, OSError, ValueError):
            return None

    def filter_elements(self, chart_elements: list[ParsedElement]) -> list[FilteredVisualAsset]:
        """Filter visual elements and exclude logos repeated across >= 2 pages."""
        candidates: list[FilteredVisualAsset] = []
        pages_by_hash: dict[str, set[int]] = defaultdict(set)

        for elem in chart_elements:
            if not elem.image_bytes:
                continue
            checked = self._standardize_and_validate(elem.image_bytes)
            if checked is None:
                continue
            png_bytes, width, height, digest = checked
            pages_by_hash[digest].add(elem.page_number)
            candidates.append(
                FilteredVisualAsset(
                    element=elem,
                    png_bytes=png_bytes,
                    width=width,
                    height=height,
                    sha256_hash=digest,
                )
            )

        accepted: list[FilteredVisualAsset] = []
        kept_repeated_large: set[str] = set()

        for asset in candidates:
            distinct_pages = len(pages_by_hash[asset.sha256_hash])
            if distinct_pages >= 2:
                ratio = asset.width / float(asset.height)
                is_large_chart_like = (
                    asset.width > 300 and asset.height > 300 and 0.4 <= ratio <= 2.5
                )
                if is_large_chart_like and asset.sha256_hash not in kept_repeated_large:
                    kept_repeated_large.add(asset.sha256_hash)
                    accepted.append(asset)
                continue
            accepted.append(asset)

        return accepted
