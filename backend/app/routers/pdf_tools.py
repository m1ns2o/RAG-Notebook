from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from ..config import get_settings
from ..db import get_db
from ..models import CropCreateRequest, CropOut, PdfMergeRequest, PdfMergeResponse
from ..services.pdf_ops import create_bbox_crop, merge_pdf_pages_lossless

router = APIRouter(prefix="/api/v1/pdf-tools", tags=["pdf-tools"])


@router.post("/merge", response_model=PdfMergeResponse)
def merge_pdfs(req: PdfMergeRequest) -> PdfMergeResponse:
    try:
        return merge_pdf_pages_lossless(req.title, req.selections)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/merged/{filename}")
def download_merged_pdf(filename: str):
    settings = get_settings()
    safe_name = Path(filename).name
    target = settings.merged_dir / safe_name
    if not target.exists():
        raise HTTPException(status_code=404, detail="병합 PDF 파일을 찾을 수 없습니다.")
    return FileResponse(
        path=str(target),
        media_type="application/pdf",
        filename=safe_name,
    )


@router.post("/crops", response_model=CropOut)
def make_crop(req: CropCreateRequest) -> CropOut:
    try:
        return create_bbox_crop(
            doc_id=req.doc_id,
            page=req.page,
            bbox=req.bbox,
            block_id=req.block_id,
            label=req.label,
            dpi=req.dpi,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/crops", response_model=list[CropOut])
def list_crops(doc_id: str | None = Query(default=None)) -> list[CropOut]:
    db = get_db()
    if doc_id:
        rows = db.fetchall(
            """
            SELECT c.*, d.title AS doc_title, d.filename AS doc_filename
            FROM crops c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE c.doc_id = ?
            ORDER BY c.created_at DESC
            """,
            (doc_id,),
        )
    else:
        rows = db.fetchall(
            """
            SELECT c.*, d.title AS doc_title, d.filename AS doc_filename
            FROM crops c
            JOIN documents d ON d.doc_id = c.doc_id
            ORDER BY c.created_at DESC
            """
        )

    return [
        CropOut(
            crop_id=r["crop_id"],
            doc_id=r["doc_id"],
            doc_name=r["doc_title"] or r["doc_filename"],
            page=int(r["page"]),
            block_id=r.get("block_id"),
            bbox=json.loads(r["bbox_json"]),
            label=r["label"],
            image_url=f"/api/v1/pdf-tools/crops/{r['crop_id']}/image",
            width=int(r["width"]),
            height=int(r["height"]),
            created_at=r["created_at"],
        )
        for r in rows
    ]


@router.get("/crops/{crop_id}/image")
def get_crop_image(crop_id: str):
    db = get_db()
    row = db.fetchone("SELECT image_path FROM crops WHERE crop_id = ?", (crop_id,))
    if not row:
        raise HTTPException(status_code=404, detail="크롭 이미지를 찾을 수 없습니다.")
    img_path = Path(row["image_path"])
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="크롭 이미지 파일이 없습니다.")
    return FileResponse(path=str(img_path), media_type="image/png")


@router.delete("/crops/{crop_id}")
def delete_crop(crop_id: str) -> dict:
    db = get_db()
    row = db.fetchone("SELECT image_path FROM crops WHERE crop_id = ?", (crop_id,))
    if not row:
        raise HTTPException(status_code=404, detail="크롭 항목을 찾을 수 없습니다.")
    Path(row["image_path"]).unlink(missing_ok=True)
    db.execute("DELETE FROM crops WHERE crop_id = ?", (crop_id,))
    return {"deleted": True, "crop_id": crop_id}
