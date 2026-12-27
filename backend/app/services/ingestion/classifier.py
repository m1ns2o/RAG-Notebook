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


def _image_coverage_stats(page: fitz.Page) -> tuple[float, float]:
    """Return `(total_image_coverage, max_single_image_coverage)` in [0.0, 1.0]."""
    page_area = float(page.rect.width * page.rect.height)
    if page_area <= 0:
        return 0.0, 0.0
    covered = 0.0
    max_single = 0.0
    try:
        for img_info in page.get_image_info(xrefs=False):
            bbox = img_info.get("bbox")
            if not bbox:
                continue
            r = fitz.Rect(bbox) & page.rect
            if not r.is_empty:
                area = float(r.width * r.height)
                covered += area
                if area > max_single:
                    max_single = area
    except Exception:
        return 0.0, 0.0
    return min(1.0, covered / page_area), min(1.0, max_single / page_area)


def _invisible_text_ratio(page: fitz.Page) -> float:
    """
    Detect PDF Text Rendering Mode 3 (`3 Tr` = invisible hidden OCR text layer) written by
    Acrobat, ABBYY, Tesseract, ScanSnap, etc. on top of scanned book pages.
    In PyMuPDF `span['char_flags']`, bit 4 (16) is Fill and bit 5 (32) is Stroke;
    `(char_flags & 48) == 0` identifies strictly invisible `render_mode == 3` text!
    """
    total_chars = 0
    invisible_chars = 0
    try:
        d = page.get_text("dict")
        for blk in d.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for line in blk.get("lines", []):
                for span in line.get("spans", []):
                    txt = "".join((span.get("text") or "").split())
                    if not txt:
                        continue
                    n = len(txt)
                    total_chars += n
                    # Default to 16 (visible filled) if char_flags is absent
                    cflags = int(span.get("char_flags", 16))
                    if (cflags & 48) == 0:
                        invisible_chars += n
    except Exception:
        return 0.0
    return (invisible_chars / total_chars) if total_chars > 0 else 0.0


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
            img_cov, max_single_img_cov = _image_coverage_stats(page)
            invis_ratio = (
                _invisible_text_ratio(page)
                if (mode == "auto" and char_count >= 20 and max_single_img_cov >= 0.55)
                else 0.0
            )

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
            elif invis_ratio >= 0.60 and max_single_img_cov >= 0.55:
                route, reason = (
                    "ocr",
                    f"pre_ocr_scanned_pdf(hidden={invis_ratio:.0%},img={max_single_img_cov:.0%})",
                )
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
