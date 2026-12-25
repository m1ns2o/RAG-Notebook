from __future__ import annotations

import asyncio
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


def parse_llamaparse_json(
    payload: dict[str, Any],
    doc_id: str,
    page_map: list[int],
) -> list[ParsedBlock]:
    """Normalize LlamaParse JSON result (with granular_bboxes / items) into canonical ParsedBlocks."""
    blocks: list[ParsedBlock] = []
    pages = payload.get("pages") or []
    for local_idx, page_obj in enumerate(pages):
        if local_idx >= len(page_map):
            continue
        orig_page = page_map[local_idx]
        pw = float(page_obj.get("width") or 0) or None
        ph = float(page_obj.get("height") or 0) or None
        items = page_obj.get("items") or page_obj.get("layout") or []
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            text = str(item.get("md") or item.get("value") or item.get("text") or "").strip()
            label = str(item.get("type") or item.get("label") or "text")
            btype = map_label_to_block_type(label)
            if not text and btype != "figure":
                continue

            raw_bbox = item.get("bBox") or item.get("bbox")
            coords: list[float] | None = None
            if isinstance(raw_bbox, dict):
                x = float(raw_bbox.get("x", 0.0))
                y = float(raw_bbox.get("y", 0.0))
                w = float(raw_bbox.get("w", raw_bbox.get("width", 0.0)))
                h = float(raw_bbox.get("h", raw_bbox.get("height", 0.0)))
                coords = [x, y, x + w, y + h]
            elif isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
                coords = [float(v) for v in raw_bbox]

            bbox = normalize_bbox(coords, pw, ph)
            blocks.append(
                ParsedBlock(
                    block_id=make_block_id(doc_id, orig_page, idx, "lp"),
                    doc_id=doc_id,
                    page=orig_page,
                    text=text or f"[그림/도표 p.{orig_page}]",
                    block_type=btype,
                    bbox=bbox,
                    parser_source="llamaparse",
                    raw_label=label,
                )
            )
    return blocks


class LlamaParseAdapter(BaseOCRAdapter):
    """Alternative OCR adapter 1: LlamaParse (Cost-effective tier + granular_bboxes)."""

    name = "llamaparse"

    def __init__(self, api_key: str | None = None) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.llamaparse_api_key
        self.tier = settings.llamaparse_tier
        self.base_url = "https://api.cloud.llamaindex.ai/api/v1/parsing"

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
                "LLAMAPARSE_API_KEY가 설정되지 않았습니다. .env 파일에 입력한 뒤 다시 시도하세요."
            )

        with fitz.open(str(pdf_path)) as src:
            valid = [p for p in page_numbers if 1 <= p <= len(src)]
            sub = fitz.open()
            for p in valid:
                sub.insert_pdf(src, from_page=p - 1, to_page=p - 1)
            sub_bytes = sub.tobytes(garbage=3, deflate=True)
            sub.close()

        headers = {"Authorization": f"Bearer {self.api_key}"}
        async with httpx.AsyncClient(
            verify=get_ssl_verify(), timeout=httpx.Timeout(180.0, connect=20.0)
        ) as client:
            files = {"file": (pdf_path.name, sub_bytes, "application/pdf")}
            form = {
                "language": "ko",
                "parsing_instruction": "Preserve Korean/English CS terms, tables, and formulas accurately.",
                "precise_bounding_box": "true",
                "tier": self.tier,
            }
            upload = await client.post(
                f"{self.base_url}/upload", headers=headers, files=files, data=form
            )
            if upload.status_code >= 400:
                raise RuntimeError(
                    f"LlamaParse 업로드 오류 (HTTP {upload.status_code}): {upload.text[:400]}"
                )
            job_id = upload.json()["id"]

            # Poll job status
            for _ in range(120):
                st = await client.get(f"{self.base_url}/job/{job_id}", headers=headers)
                st.raise_for_status()
                status = st.json().get("status", "")
                if status == "SUCCESS":
                    break
                if status in ("ERROR", "CANCELED"):
                    raise RuntimeError(f"LlamaParse 작업 실패: {st.text[:300]}")
                await asyncio.sleep(2.0)
            else:
                raise RuntimeError("LlamaParse 작업 시간 초과")

            res = await client.get(
                f"{self.base_url}/job/{job_id}/result/json", headers=headers
            )
            res.raise_for_status()
            return parse_llamaparse_json(res.json(), doc_id, valid)
