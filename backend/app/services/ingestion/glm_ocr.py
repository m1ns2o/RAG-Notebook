from __future__ import annotations

import asyncio
import base64
from pathlib import Path
from typing import Any

import fitz
import httpx

from ...config import get_settings
from ...models import ParsedBlock
from ..http_utils import get_ssl_verify
from .base import (
    BaseOCRAdapter,
    make_block_id,
    map_label_to_block_type,
    normalize_bbox,
)


def split_pdf_batches(
    pdf_path: Path,
    page_numbers: list[int],
    max_pages: int = 100,
    max_mb: int = 45,
) -> list[tuple[list[int], bytes]]:
    """
    Build lossless sub-PDF byte payloads containing only `page_numbers`,
    automatically chunked so each batch satisfies <= max_pages AND <= max_mb.
    O(N) fast path when source PDF fits under `max_mb`, avoiding O(N^2) re-serialization.
    Returns list of (original_1based_page_numbers, pdf_bytes).
    """
    max_bytes = max_mb * 1024 * 1024
    batches: list[tuple[list[int], bytes]] = []
    if not page_numbers:
        return batches

    try:
        src_file_size = pdf_path.stat().st_size
    except OSError:
        src_file_size = max_bytes + 1

    with fitz.open(str(pdf_path)) as src:
        valid_pages = [p for p in page_numbers if 1 <= p <= len(src)]
        if not valid_pages:
            return batches

        # Fast O(N) path: when the whole PDF is already under max_mb, slice by max_pages directly
        if src_file_size <= max_bytes:
            for start in range(0, len(valid_pages), max_pages):
                chunk_pages = valid_pages[start : start + max_pages]
                out_doc = fitz.open()
                for p in chunk_pages:
                    out_doc.insert_pdf(src, from_page=p - 1, to_page=p - 1)
                pdf_bytes = out_doc.tobytes(garbage=3, deflate=True)
                out_doc.close()
                if len(pdf_bytes) <= max_bytes or len(chunk_pages) == 1:
                    batches.append((chunk_pages, pdf_bytes))
                else:
                    # Rare case: decompressed subset grew above max_bytes -> split in half
                    mid = len(chunk_pages) // 2
                    for sub in (chunk_pages[:mid], chunk_pages[mid:]):
                        sub_doc = fitz.open()
                        for p in sub:
                            sub_doc.insert_pdf(src, from_page=p - 1, to_page=p - 1)
                        batches.append((sub, sub_doc.tobytes(garbage=3, deflate=True)))
                        sub_doc.close()
            return batches

        # Large-file path (> max_mb): estimate byte growth incrementally & only serialize near limit
        avg_page_est = max(4096, src_file_size // max(1, len(src)))
        cur_pages: list[int] = []
        cur_est = 0
        cur_doc = fitz.open()

        for p in valid_pages:
            if len(cur_pages) >= max_pages:
                batches.append((cur_pages, cur_doc.tobytes(garbage=3, deflate=True)))
                cur_doc.close()
                cur_doc = fitz.open()
                cur_pages = []
                cur_est = 0

            if cur_pages and (cur_est + avg_page_est) >= int(max_bytes * 0.85):
                cur_bytes = cur_doc.tobytes(garbage=2, deflate=True)
                cur_est = len(cur_bytes)
                if cur_est + avg_page_est > max_bytes:
                    batches.append((cur_pages, cur_bytes))
                    cur_doc.close()
                    cur_doc = fitz.open()
                    cur_pages = []
                    cur_est = 0

            cur_doc.insert_pdf(src, from_page=p - 1, to_page=p - 1)
            cur_pages.append(p)
            cur_est += avg_page_est

        if cur_pages:
            batches.append((cur_pages, cur_doc.tobytes(garbage=3, deflate=True)))
        cur_doc.close()

    return batches


def parse_glm_ocr_response(
    payload: dict[str, Any],
    doc_id: str,
    batch_page_map: list[int],
) -> list[ParsedBlock]:
    """
    Normalize Z.ai GLM-OCR layout_parsing response into canonical ParsedBlock objects.
    Handles both nested per-page `layout_details` (list[list[dict]]) and flat list[dict]
    with `page_idx`, plus pixel / 0..1000 / 0..1 `bbox_2d` scales.
    """
    blocks: list[ParsedBlock] = []
    data_info = payload.get("data_info") or {}
    pages_meta = data_info.get("pages") or []
    layout_details = payload.get("layout_details")

    def _page_dims(local_idx: int, item: dict[str, Any]) -> tuple[float | None, float | None]:
        w = item.get("width")
        h = item.get("height")
        if w and h:
            return float(w), float(h)
        if 0 <= local_idx < len(pages_meta):
            pm = pages_meta[local_idx] or {}
            if pm.get("width") and pm.get("height"):
                return float(pm["width"]), float(pm["height"])
        return None, None

    if isinstance(layout_details, list) and layout_details:
        # Format A: nested list[list[dict]] per page
        if isinstance(layout_details[0], list):
            for local_page_idx, page_items in enumerate(layout_details):
                if local_page_idx >= len(batch_page_map):
                    continue
                orig_page = batch_page_map[local_page_idx]
                for idx, item in enumerate(page_items):
                    if not isinstance(item, dict):
                        continue
                    content = str(item.get("content") or item.get("text") or "").strip()
                    label = item.get("label") or item.get("native_label") or "text"
                    btype = map_label_to_block_type(label)
                    if not content and btype != "figure":
                        continue
                    pw, ph = _page_dims(local_page_idx, item)
                    bbox = normalize_bbox(item.get("bbox_2d"), pw, ph)
                    blocks.append(
                        ParsedBlock(
                            block_id=make_block_id(doc_id, orig_page, idx, "glm"),
                            doc_id=doc_id,
                            page=orig_page,
                            text=content or f"[그림/도표 p.{orig_page}]",
                            block_type=btype,
                            bbox=bbox,
                            parser_source="glm_ocr",
                            raw_label=str(label),
                        )
                    )
        else:
            # Format B: flat list[dict] with page_idx
            per_page_counter: dict[int, int] = {}
            for item in layout_details:
                if not isinstance(item, dict):
                    continue
                local_page_idx = int(item.get("page_idx", 0))
                if local_page_idx < 0 or local_page_idx >= len(batch_page_map):
                    continue
                orig_page = batch_page_map[local_page_idx]
                idx = per_page_counter.get(orig_page, 0)
                per_page_counter[orig_page] = idx + 1
                content = str(item.get("content") or item.get("text") or "").strip()
                label = item.get("label") or item.get("native_label") or "text"
                btype = map_label_to_block_type(label)
                if not content and btype != "figure":
                    continue
                pw, ph = _page_dims(local_page_idx, item)
                bbox = normalize_bbox(item.get("bbox_2d"), pw, ph)
                blocks.append(
                    ParsedBlock(
                        block_id=make_block_id(doc_id, orig_page, idx, "glm"),
                        doc_id=doc_id,
                        page=orig_page,
                        text=content or f"[그림/도표 p.{orig_page}]",
                        block_type=btype,
                        bbox=bbox,
                        parser_source="glm_ocr",
                        raw_label=str(label),
                    )
                )

    # Fallback: if API only returned `md_results` without layout_details
    if not blocks and payload.get("md_results") and batch_page_map:
        md_text = str(payload["md_results"]).strip()
        if md_text:
            blocks.append(
                ParsedBlock(
                    block_id=make_block_id(doc_id, batch_page_map[0], 0, "glm"),
                    doc_id=doc_id,
                    page=batch_page_map[0],
                    text=md_text,
                    block_type="paragraph",
                    bbox=None,
                    parser_source="glm_ocr",
                    raw_label="md_fallback",
                )
            )

    return blocks


class GLMOCRAdapter(BaseOCRAdapter):
    """Primary OCR adapter: Z.ai GLM-OCR layout_parsing API with 100p/50MB auto-splitting."""

    name = "glm_ocr"

    def __init__(self, api_key: str | None = None, url: str | None = None) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.zai_api_key
        self.url = url or settings.zai_layout_parsing_url
        self.model = settings.glm_ocr_model
        self.max_pages = settings.glm_ocr_max_pages_per_batch
        self.max_mb = settings.glm_ocr_max_mb_per_batch

    async def parse_pdf_pages(
        self,
        pdf_path: Path,
        doc_id: str,
        page_numbers: list[int],
    ) -> list[ParsedBlock]:
        if not page_numbers:
            return []
        if not self.api_key:
            raise RuntimeError(
                "ZAI_API_KEY가 설정되지 않았습니다. .env 파일에 ZAI_API_KEY를 입력한 뒤 다시 시도하세요."
            )

        batches = await asyncio.to_thread(
            split_pdf_batches,
            pdf_path,
            page_numbers,
            self.max_pages,
            self.max_mb,
        )
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        sem = asyncio.Semaphore(3)
        async with httpx.AsyncClient(
            verify=get_ssl_verify(), timeout=httpx.Timeout(240.0, connect=20.0)
        ) as client:
            async def _run_batch(batch_pages: list[int], pdf_bytes: bytes) -> list[ParsedBlock]:
                async with sem:
                    b64 = base64.b64encode(pdf_bytes).decode("ascii")
                    body = {
                        "model": self.model,
                        "file": f"data:application/pdf;base64,{b64}",
                        "need_layout_visualization": False,
                    }
                    resp = await client.post(self.url, headers=headers, json=body)
                    if resp.status_code >= 400:
                        raise RuntimeError(
                            f"GLM-OCR API 오류 (HTTP {resp.status_code}): {resp.text[:400]}"
                        )
                    return parse_glm_ocr_response(resp.json(), doc_id, batch_pages)

            per_batch_blocks = await asyncio.gather(
                *(_run_batch(bp, pb) for bp, pb in batches)
            )

        all_blocks: list[ParsedBlock] = []
        for b_list in per_batch_blocks:
            all_blocks.extend(b_list)
        return all_blocks
