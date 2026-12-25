from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable

from ...models import BBox, BlockType, ParsedBlock


def make_block_id(doc_id: str, page: int, idx: int, prefix: str = "blk") -> str:
    short = uuid.uuid4().hex[:8]
    return f"{prefix}_{doc_id[:8]}_p{page}_{idx}_{short}"


def normalize_bbox(
    coords: Iterable[float] | None,
    page_width: float | None = None,
    page_height: float | None = None,
    scale_hint: float | None = None,
) -> BBox | None:
    """Normalize bbox [x1, y1, x2, y2] strictly into [0.0, 1.0] top-left origin."""
    if coords is None:
        return None
    vals = [float(v) for v in coords]
    if len(vals) != 4:
        return None
    x1, y1, x2, y2 = vals

    max_val = max(abs(x1), abs(y1), abs(x2), abs(y2))
    if max_val <= 1.001 and min(vals) >= -0.001:
        nx1, ny1, nx2, ny2 = x1, y1, x2, y2
    elif scale_hint and scale_hint > 0:
        nx1, ny1, nx2, ny2 = (
            x1 / scale_hint,
            y1 / scale_hint,
            x2 / scale_hint,
            y2 / scale_hint,
        )
    elif page_width and page_height and page_width > 0 and page_height > 0:
        nx1, ny1, nx2, ny2 = (
            x1 / page_width,
            y1 / page_height,
            x2 / page_width,
            y2 / page_height,
        )
    elif max_val <= 1000.5:
        nx1, ny1, nx2, ny2 = x1 / 1000.0, y1 / 1000.0, x2 / 1000.0, y2 / 1000.0
    else:
        return None

    x_min, x_max = sorted((nx1, nx2))
    y_min, y_max = sorted((ny1, ny2))
    clamped = [
        round(max(0.0, min(1.0, x_min)), 5),
        round(max(0.0, min(1.0, y_min)), 5),
        round(max(0.0, min(1.0, x_max)), 5),
        round(max(0.0, min(1.0, y_max)), 5),
    ]
    if clamped[2] - clamped[0] <= 1e-4 or clamped[3] - clamped[1] <= 1e-4:
        return None
    return clamped


def union_bboxes(bboxes: list[BBox | None]) -> BBox | None:
    valid = [b for b in bboxes if b and len(b) == 4]
    if not valid:
        return None
    return [
        round(min(b[0] for b in valid), 5),
        round(min(b[1] for b in valid), 5),
        round(max(b[2] for b in valid), 5),
        round(max(b[3] for b in valid), 5),
    ]


def map_label_to_block_type(label: str | None) -> BlockType:
    if not label:
        return "paragraph"
    low = label.lower().strip()
    if any(k in low for k in ("title", "heading", "header", "section")):
        return "heading"
    if "table" in low:
        return "table"
    if any(k in low for k in ("fig", "image", "picture", "chart", "diagram")):
        return "figure"
    if any(k in low for k in ("formula", "equation", "math")):
        return "formula"
    if "code" in low:
        return "code"
    if "list" in low:
        return "list"
    if any(k in low for k in ("text", "paragraph", "body", "caption", "footnote")):
        return "paragraph"
    return "other"


class BaseOCRAdapter(ABC):
    """Common OCR adapter interface returning canonical ParsedBlock entries."""

    name: str = "base"

    @abstractmethod
    async def parse_pdf_pages(
        self,
        pdf_path: Path,
        doc_id: str,
        page_numbers: list[int],
    ) -> list[ParsedBlock]:
        """Parse specific 1-based page numbers from pdf_path into normalized ParsedBlocks."""
        raise NotImplementedError
