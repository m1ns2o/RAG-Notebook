from __future__ import annotations

import re
import statistics
from pathlib import Path

import fitz

from ...models import BlockType, ParsedBlock
from .base import make_block_id, normalize_bbox


MONOSPACE_HINTS = ("mono", "courier", "consola", "menlo", "code", "d2coding", "fixed")
LIST_RE = re.compile(r"^\s*([•\-–—*]|\d+[\.\)]|[가-힣]\)|\([0-9]+\))\s+")
HEADING_RE = re.compile(r"^\s*(제?\s*\d+\s*[장절관편]|[0-9]+(\.[0-9]+){0,3}\.?|[IVXLCDM]+\.)\s+\S")
MEANINGFUL_CHAR_RE = re.compile(r"[A-Za-z0-9가-힣]")


def _extract_block_text_and_style(block: dict) -> tuple[str, float, bool, bool]:
    lines_out: list[str] = []
    sizes: list[float] = []
    bold_chars = 0
    mono_chars = 0
    total_chars = 0

    for line in block.get("lines", []):
        spans_text: list[str] = []
        for span in line.get("spans", []):
            txt = span.get("text", "")
            if not txt:
                continue
            spans_text.append(txt)
            n = len(txt.strip())
            if n > 0:
                total_chars += n
                sizes.append(float(span.get("size", 10.0)))
                flags = int(span.get("flags", 0))
                font_name = str(span.get("font", "")).lower()
                if (flags & 16) or "bold" in font_name:
                    bold_chars += n
                if (flags & 8) or any(h in font_name for h in MONOSPACE_HINTS):
                    mono_chars += n
        line_str = "".join(spans_text).rstrip()
        if line_str:
            lines_out.append(line_str)

    text = "\n".join(lines_out).strip()
    avg_size = statistics.median(sizes) if sizes else 10.0
    is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.65
    is_mono = total_chars > 0 and (mono_chars / total_chars) >= 0.60
    return text, avg_size, is_bold, is_mono


def _classify_block(
    text: str,
    avg_size: float,
    median_size: float,
    is_bold: bool,
    is_mono: bool,
) -> BlockType:
    if (
        is_mono
        and len(text) >= 12
        and len(MEANINGFUL_CHAR_RE.findall(text)) >= 3
        and ("\n" in text or any(tok in text for tok in ("{", "}", "def ", "int ", "for ", "while ", "return ")))
    ):
        return "code"
    if len(text) <= 120 and "\n" not in text:
        if avg_size >= median_size * 1.18 or (is_bold and HEADING_RE.match(text)):
            return "heading"
        if is_bold and avg_size >= median_size * 1.05 and len(text) <= 70:
            return "heading"
    if LIST_RE.match(text):
        return "list"
    return "paragraph"


def _page_might_have_table(page: fitz.Page) -> bool:
    """
    Conservative zero-miss pre-check before calling expensive `page.find_tables()`.
    PyMuPDF's default `find_tables()` uses vector line/rect strategies; a page with
    fewer than 2 visible vector line/rect segments (>= 15pt) inside the main body
    area (ignoring single decorative header/footer rules in the extreme top/bottom 7%
    margins) cannot form a ruled table. Even minimal academic 2-rule booktabs tables
    in the body pass this check cleanly.
    """
    try:
        drawings = page.get_drawings()
    except Exception:
        return True
    if len(drawings) < 2:
        return False
    ph = float(page.rect.height) or 842.0
    top_margin = ph * 0.07
    bot_margin = ph * 0.93
    rule_count = 0
    for d in drawings:
        rect = d.get("rect")
        if rect is None:
            continue
        w = float(rect.width)
        h = float(rect.height)
        if w < 15.0 and h < 15.0:
            continue
        # Ignore thin decorative header/footer horizontal rules in extreme margins
        if h <= 4.0 and (float(rect.y1) <= top_margin or float(rect.y0) >= bot_margin):
            continue
        rule_count += 1
        if rule_count >= 2:
            return True
    return False


def parse_digital_pages_pymupdf(
    pdf_path: Path,
    doc_id: str,
    page_numbers: list[int],
) -> list[ParsedBlock]:
    """Extract text blocks, tables, and figures with normalized [0..1] bboxes locally via PyMuPDF."""
    blocks_out: list[ParsedBlock] = []
    heading_stack: list[tuple[float, str]] = []

    with fitz.open(str(pdf_path)) as doc:
        for page_num in page_numbers:
            if page_num < 1 or page_num > len(doc):
                continue
            page = doc[page_num - 1]
            pw = float(page.rect.width)
            ph = float(page.rect.height)
            page_dict = page.get_text("dict", sort=True)
            raw_blocks = page_dict.get("blocks", [])

            # Compute page median font size for heading detection
            all_sizes: list[float] = []
            for rb in raw_blocks:
                if rb.get("type") != 0:
                    continue
                for line in rb.get("lines", []):
                    for span in line.get("spans", []):
                        if span.get("text", "").strip():
                            all_sizes.append(float(span.get("size", 10.0)))
            median_size = statistics.median(all_sizes) if all_sizes else 10.0

            # Conservative table detection: only invoke find_tables() when vector rules exist
            table_rects: list[fitz.Rect] = []
            block_idx = 0
            if _page_might_have_table(page):
                try:
                    finder = page.find_tables()
                    for tbl in getattr(finder, "tables", []):
                        rows = tbl.extract() or []
                        non_empty_rows = [
                            [str(cell or "").strip().replace("\n", " ") for cell in row]
                            for row in rows
                            if any(str(c or "").strip() for c in row)
                        ]
                        if len(non_empty_rows) >= 2 and len(non_empty_rows[0]) >= 2:
                            header = non_empty_rows[0]
                            md_lines = [
                                "| " + " | ".join(header) + " |",
                                "| " + " | ".join(["---"] * len(header)) + " |",
                            ]
                            for row in non_empty_rows[1:]:
                                padded = (row + [""] * len(header))[: len(header)]
                                md_lines.append("| " + " | ".join(padded) + " |")
                            tbl_text = "\n".join(md_lines)
                            t_rect = fitz.Rect(tbl.bbox)
                            table_rects.append(t_rect)
                            norm = normalize_bbox(tbl.bbox, pw, ph)
                            heading_path = " > ".join(h for _, h in heading_stack)
                            blocks_out.append(
                                ParsedBlock(
                                    block_id=make_block_id(doc_id, page_num, block_idx, "pmt"),
                                    doc_id=doc_id,
                                    page=page_num,
                                    text=tbl_text,
                                    block_type="table",
                                    bbox=norm,
                                    parser_source="pymupdf",
                                    heading_path=heading_path,
                                    confidence=1.0,
                                )
                            )
                            block_idx += 1
                except Exception:
                    table_rects = []

            for rb in raw_blocks:
                btype = rb.get("type")
                rb_bbox = rb.get("bbox")
                if not rb_bbox:
                    continue
                rect = fitz.Rect(rb_bbox)

                # Skip text blocks already captured cleanly inside a detected table
                if btype == 0 and table_rects:
                    overlaps_table = False
                    for tr in table_rects:
                        inter = rect & tr
                        if not inter.is_empty and rect.get_area() > 0:
                            if inter.get_area() / rect.get_area() >= 0.75:
                                overlaps_table = True
                                break
                    if overlaps_table:
                        continue

                norm_bbox = normalize_bbox(rb_bbox, pw, ph)
                if btype == 1:
                    # Image / figure block (ignore tiny icons/lines)
                    if norm_bbox and (norm_bbox[2] - norm_bbox[0]) >= 0.08 and (norm_bbox[3] - norm_bbox[1]) >= 0.05:
                        heading_path = " > ".join(h for _, h in heading_stack)
                        blocks_out.append(
                            ParsedBlock(
                                block_id=make_block_id(doc_id, page_num, block_idx, "pmf"),
                                doc_id=doc_id,
                                page=page_num,
                                text=f"[그림/도표 p.{page_num}]",
                                block_type="figure",
                                bbox=norm_bbox,
                                parser_source="pymupdf",
                                heading_path=heading_path,
                                confidence=1.0,
                            )
                        )
                        block_idx += 1
                    continue

                if btype != 0:
                    continue

                text, avg_size, is_bold, is_mono = _extract_block_text_and_style(rb)
                if not text or not MEANINGFUL_CHAR_RE.search(text):
                    continue

                kind = _classify_block(text, avg_size, median_size, is_bold, is_mono)
                if kind == "heading":
                    clean_h = " ".join(text.split())[:100]
                    while heading_stack and heading_stack[-1][0] <= avg_size + 0.5:
                        heading_stack.pop()
                    heading_stack.append((avg_size, clean_h))
                    if len(heading_stack) > 4:
                        heading_stack = heading_stack[-4:]

                heading_path = " > ".join(h for _, h in heading_stack)
                blocks_out.append(
                    ParsedBlock(
                        block_id=make_block_id(doc_id, page_num, block_idx, "pm"),
                        doc_id=doc_id,
                        page=page_num,
                        text=text,
                        block_type=kind,
                        bbox=norm_bbox,
                        parser_source="pymupdf",
                        heading_path=heading_path,
                        confidence=1.0,
                    )
                )
                block_idx += 1

    return blocks_out
