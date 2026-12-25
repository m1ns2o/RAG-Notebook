from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException

from ..db import get_db, utc_now_iso
from ..models import (
    OcrBenchmarkProviderResult,
    OcrBenchmarkRequest,
    OcrBenchmarkResponse,
)
from ..services.ingestion.factory import get_ocr_adapter

router = APIRouter(prefix="/api/v1/ocr-benchmark", tags=["ocr-benchmark"])


@router.post("/run", response_model=OcrBenchmarkResponse)
async def run_ocr_benchmark(req: OcrBenchmarkRequest) -> OcrBenchmarkResponse:
    """
    Compare 1..N OCR adapters (glm_ocr, llamaparse, mistral_ocr) on 5~10 sample pages
    before committing to paid bulk OCR parsing. Stores full ParsedBlocks so the UI
    can overlay each engine's bbox directly on the original PDF side-tab.
    """
    db = get_db()
    doc = db.fetchone("SELECT doc_id, file_path, page_count FROM documents WHERE doc_id = ?", (req.doc_id,))
    if not doc:
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")

    pdf_path = Path(doc["file_path"])
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="원본 PDF 파일이 없습니다.")

    max_p = int(doc["page_count"])
    p_start = max(1, min(req.page_start, max_p))
    p_end = max(p_start, min(req.page_end, max_p))
    pages = list(range(p_start, p_end + 1))
    if len(pages) > 15:
        raise HTTPException(
            status_code=400,
            detail="샘플 OCR 비교는 비용 보호를 위해 1회 최대 15페이지까지만 허용됩니다.",
        )

    results: list[OcrBenchmarkProviderResult] = []
    for provider in req.providers:
        t0 = time.perf_counter()
        try:
            adapter = get_ocr_adapter(provider)
            blocks = await adapter.parse_pdf_pages(pdf_path, req.doc_id, pages)
            elapsed = int((time.perf_counter() - t0) * 1000)
            avg_len = (
                sum(len(b.text) for b in blocks) / len(blocks) if blocks else 0.0
            )
            with_bbox = sum(1 for b in blocks if b.bbox is not None)
            bbox_cov = (with_bbox / len(blocks)) if blocks else 0.0
            results.append(
                OcrBenchmarkProviderResult(
                    provider=provider,
                    status="ok",
                    elapsed_ms=elapsed,
                    block_count=len(blocks),
                    avg_text_len=round(avg_len, 1),
                    bbox_coverage=round(bbox_cov, 3),
                    blocks=blocks,
                )
            )
        except Exception as exc:
            elapsed = int((time.perf_counter() - t0) * 1000)
            results.append(
                OcrBenchmarkProviderResult(
                    provider=provider,
                    status="error",
                    elapsed_ms=elapsed,
                    block_count=0,
                    avg_text_len=0.0,
                    bbox_coverage=0.0,
                    error=str(exc),
                    blocks=[],
                )
            )

    benchmark_id = f"bmk_{uuid.uuid4().hex[:10]}"
    now = utc_now_iso()
    db.execute(
        """
        INSERT INTO ocr_benchmarks (benchmark_id, doc_id, pages_json, results_json, created_at)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            benchmark_id,
            req.doc_id,
            json.dumps(pages),
            json.dumps([r.model_dump() for r in results], ensure_ascii=False),
            now,
        ),
    )

    return OcrBenchmarkResponse(
        benchmark_id=benchmark_id,
        doc_id=req.doc_id,
        pages=pages,
        results=results,
        created_at=now,
    )


@router.get("", response_model=list[OcrBenchmarkResponse])
def list_benchmarks() -> list[OcrBenchmarkResponse]:
    db = get_db()
    rows = db.fetchall("SELECT * FROM ocr_benchmarks ORDER BY created_at DESC LIMIT 20")
    out: list[OcrBenchmarkResponse] = []
    for r in rows:
        out.append(
            OcrBenchmarkResponse(
                benchmark_id=r["benchmark_id"],
                doc_id=r["doc_id"],
                pages=json.loads(r["pages_json"]),
                results=[
                    OcrBenchmarkProviderResult(**item)
                    for item in json.loads(r["results_json"])
                ],
                created_at=r["created_at"],
            )
        )
    return out
