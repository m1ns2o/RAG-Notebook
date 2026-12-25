from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import fitz

from ...models import ParseModeType


@dataclass
class PageClassification:
    page: int  # 1-based
    route: Literal["digital", "ocr"]
    reason: str
    char_count: int
    garble_ratio: float
    image_coverage: float


def _garble_ratio(text: str) -> float:
    if not text:
        return 0.0
    non_ws = [ch for ch in text if not ch.isspace()]
    if not non_ws:
        return 0.0
    bad = 0
    for ch in non_ws:
        code = ord(ch)
        if ch == "\ufffd" or (0xE000 <= code <= 0xF8FF) or (code < 32 and ch not in "\t\n\r"):
            bad += 1
    return bad / len(non_ws)


def _image_coverage_ratio(page: fitz.Page) -> float:
    page_area = float(page.rect.width * page.rect.height)
    if page_area <= 0:
        return 0.0
    covered = 0.0
    try:
        for img_info in page.get_image_info(xrefs=False):
            bbox = img_info.get("bbox")
            if not bbox:
                continue
            r = fitz.Rect(bbox) & page.rect
            if not r.is_empty:
                covered += float(r.width * r.height)
    except Exception:
        return 0.0
    return min(1.0, covered / page_area)


def classify_pdf_pages(
    pdf_path: Path,
    mode: ParseModeType = "auto",
) -> list[PageClassification]:
    """Inspect every page of a PDF and decide whether local PyMuPDF suffices or Cloud OCR is needed."""
    results: list[PageClassification] = []
    with fitz.open(str(pdf_path)) as doc:
        for idx, page in enumerate(doc):
            page_num = idx + 1
            raw_text = page.get_text("text") or ""
            stripped = "".join(raw_text.split())
            char_count = len(stripped)
            garble = _garble_ratio(raw_text)
            img_cov = _image_coverage_ratio(page)

            if mode == "force_pymupdf":
                results.append(
                    PageClassification(
                        page=page_num,
                        route="digital",
                        reason="force_pymupdf",
                        char_count=char_count,
                        garble_ratio=garble,
                        image_coverage=img_cov,
                    )
                )
                continue

            if mode == "force_ocr":
                results.append(
                    PageClassification(
                        page=page_num,
                        route="ocr",
                        reason="force_ocr",
                        char_count=char_count,
                        garble_ratio=garble,
                        image_coverage=img_cov,
                    )
                )
                continue

            # Auto heuristic routing
            if garble > 0.08:
                route, reason = "ocr", f"garbled_encoding({garble:.2%})"
            elif char_count < 40 and img_cov >= 0.20:
                route, reason = "ocr", f"scanned_image(chars={char_count},img={img_cov:.2%})"
            elif img_cov >= 0.68 and char_count < 220:
                route, reason = "ocr", f"heavy_image_low_text(chars={char_count},img={img_cov:.2%})"
            elif char_count < 10 and len(page.get_images(full=False)) > 0:
                route, reason = "ocr", "image_only_page"
            else:
                route, reason = "digital", "clean_text_layer"

            results.append(
                PageClassification(
                    page=page_num,
                    route=route,
                    reason=reason,
                    char_count=char_count,
                    garble_ratio=round(garble, 4),
                    image_coverage=round(img_cov, 4),
                )
            )
    return results
