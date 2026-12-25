from __future__ import annotations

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


def parse_mistral_ocr_response(
    payload: dict[str, Any],
    doc_id: str,
    page_map: list[int],
) -> list[ParsedBlock]:
    """Normalize Mistral OCR 4.1 JSON response into canonical ParsedBlock objects."""
    blocks: list[ParsedBlock] = []
    pages = payload.get("pages") or []
    for local_idx, page_obj in enumerate(pages):
        if local_idx >= len(page_map):
            continue
        orig_page = page_map[local_idx]
        dims = page_obj.get("dimensions") or {}
        pw = float(dims.get("width") or 0) or None
        ph = float(dims.get("height") or 0) or None

        idx = 0
        # Structured blocks/elements if annotated mode returns them
        elements = page_obj.get("elements") or page_obj.get("blocks") or []
        for elem in elements:
            if not isinstance(elem, dict):
                continue
            text = str(elem.get("content") or elem.get("text") or "").strip()
            label = str(elem.get("type") or elem.get("label") or "paragraph")
            btype = map_label_to_block_type(label)
            if not text and btype != "figure":
                continue
            raw_bbox = elem.get("bbox")
            bbox = normalize_bbox(raw_bbox, pw, ph)
            blocks.append(
                ParsedBlock(
                    block_id=make_block_id(doc_id, orig_page, idx, "mis"),
                    doc_id=doc_id,
                    page=orig_page,
                    text=text or f"[그림/도표 p.{orig_page}]",
                    block_type=btype,
                    bbox=bbox,
                    parser_source="mistral_ocr",
                    raw_label=label,
                )
            )
            idx += 1

        # Images with explicit bounding boxes
        for img in page_obj.get("images") or []:
            if not isinstance(img, dict):
                continue
            coords = [
                img.get("top_left_x"),
                img.get("top_left_y"),
                img.get("bottom_right_x"),
                img.get("bottom_right_y"),
            ]
            if all(v is not None for v in coords):
                bbox = normalize_bbox([float(v) for v in coords], pw, ph)
                blocks.append(
                    ParsedBlock(
                        block_id=make_block_id(doc_id, orig_page, idx, "misi"),
                        doc_id=doc_id,
                        page=orig_page,
                        text=str(img.get("image_annotation") or f"[그림/도표 p.{orig_page}]"),
                        block_type="figure",
                        bbox=bbox,
                        parser_source="mistral_ocr",
                        raw_label="image",
                    )
                )
                idx += 1

        # Fallback: split markdown paragraphs if no granular elements returned
        if not elements:
            md = str(page_obj.get("markdown") or "").strip()
            if md:
                for para in [p.strip() for p in md.split("\n\n") if p.strip()]:
                    btype = "heading" if para.startswith("#") else (
                        "table" if para.startswith("|") else "paragraph"
                    )
                    blocks.append(
                        ParsedBlock(
                            block_id=make_block_id(doc_id, orig_page, idx, "mis"),
                            doc_id=doc_id,
                            page=orig_page,
                            text=para,
                            block_type=btype,
                            bbox=None,
                            parser_source="mistral_ocr",
                            raw_label="markdown_para",
                        )
                    )
                    idx += 1

    return blocks


class MistralOCRAdapter(BaseOCRAdapter):
    """Alternative OCR adapter 2: Mistral OCR 4.1."""

    name = "mistral_ocr"

    def __init__(self, api_key: str | None = None) -> None:
        settings = get_settings()
        self.api_key = api_key if api_key is not None else settings.mistral_api_key
        self.model = settings.mistral_ocr_model
        self.url = "https://api.mistral.ai/v1/ocr"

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
                "MISTRAL_API_KEY가 설정되지 않았습니다. .env 파일에 입력한 뒤 다시 시도하세요."
            )

        with fitz.open(str(pdf_path)) as src:
            valid = [p for p in page_numbers if 1 <= p <= len(src)]
            sub = fitz.open()
            for p in valid:
                sub.insert_pdf(src, from_page=p - 1, to_page=p - 1)
            sub_bytes = sub.tobytes(garbage=3, deflate=True)
            sub.close()

        b64 = base64.b64encode(sub_bytes).decode("ascii")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "document": {
                "type": "document_url",
                "document_url": f"data:application/pdf;base64,{b64}",
            },
            "include_image_base64": False,
        }
        async with httpx.AsyncClient(
            verify=get_ssl_verify(), timeout=httpx.Timeout(180.0, connect=20.0)
        ) as client:
            resp = await client.post(self.url, headers=headers, json=body)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Mistral OCR 오류 (HTTP {resp.status_code}): {resp.text[:400]}"
                )
            return parse_mistral_ocr_response(resp.json(), doc_id, valid)
