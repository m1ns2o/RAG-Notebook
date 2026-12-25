from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

import fitz

from ..config import get_settings
from ..db import get_db, utc_now_iso
from ..models import BBox, CropOut, MergePageSelection, PdfMergeResponse


SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9가-힣_\-\.\s]+")


def _safe_stem(name: str) -> str:
    cleaned = SAFE_FILENAME_RE.sub("_", name.strip()).strip(" ._")
    return cleaned[:80] or "merged_study"


def merge_pdf_pages_lossless(
    title: str,
    selections: list[MergePageSelection],
) -> PdfMergeResponse:
    """
    Losslessly merge selected 1-based pages across one or multiple source PDFs using
    PyMuPDF `insert_pdf` (zero rasterization; preserves vectors, fonts, and embedded images)
    and attach an automatic TOC bookmark per source section.
    """
    db = get_db()
    settings = get_settings()
    settings.ensure_dirs()

    merge_id = f"mrg_{uuid.uuid4().hex[:12]}"
    filename = f"{_safe_stem(title)}_{merge_id[-6:]}.pdf"
    out_path = settings.merged_dir / filename

    out_doc = fitz.open()
    toc: list[list] = []
    out_page_cursor = 1

    try:
        for sel in selections:
            doc_row = db.fetchone(
                "SELECT doc_id, title, filename, file_path FROM documents WHERE doc_id = ?",
                (sel.doc_id,),
            )
            if not doc_row:
                raise FileNotFoundError(f"문서를 찾을 수 없습니다: {sel.doc_id}")
            src_path = Path(doc_row["file_path"])
            if not src_path.exists():
                raise FileNotFoundError(f"원본 PDF 파일이 없습니다: {src_path}")

            sec_label = sel.section_title or f"{doc_row['title']} (p.{','.join(map(str, sel.pages[:5]))})"
            toc.append([1, sec_label, out_page_cursor])

            with fitz.open(str(src_path)) as src_doc:
                max_p = len(src_doc)
                for p in sel.pages:
                    if p < 1 or p > max_p:
                        raise ValueError(
                            f"페이지 범위 오류: {doc_row['title']}은 1~{max_p}페이지까지입니다 (요청: {p})"
                        )
                    out_doc.insert_pdf(src_doc, from_page=p - 1, to_page=p - 1)
                    out_page_cursor += 1

        if len(out_doc) == 0:
            raise ValueError("병합할 페이지가 없습니다.")

        if toc:
            out_doc.set_toc(toc)
        out_doc.save(str(out_path), garbage=3, deflate=True)
        total_pages = len(out_doc)
    finally:
        out_doc.close()

    return PdfMergeResponse(
        merge_id=merge_id,
        filename=filename,
        total_pages=total_pages,
        download_url=f"/api/v1/pdf-tools/merged/{filename}",
    )


def create_bbox_crop(
    doc_id: str,
    page: int,
    bbox: BBox,
    block_id: str | None = None,
    label: str = "",
    dpi: int = 300,
) -> CropOut:
    """Render a crisp high-DPI PNG crop of a normalized [x1, y1, x2, y2] bbox region on a PDF page."""
    db = get_db()
    settings = get_settings()
    settings.ensure_dirs()

    doc_row = db.fetchone(
        "SELECT doc_id, title, filename, file_path FROM documents WHERE doc_id = ?",
        (doc_id,),
    )
    if not doc_row:
        raise FileNotFoundError(f"문서를 찾을 수 없습니다: {doc_id}")
    src_path = Path(doc_row["file_path"])
    if not src_path.exists():
        raise FileNotFoundError(f"원본 PDF 파일이 없습니다: {src_path}")

    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in bbox]
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    if x2 - x1 < 0.005 or y2 - y1 < 0.005:
        raise ValueError("크롭 영역이 너무 작습니다.")

    crop_id = f"crp_{uuid.uuid4().hex[:12]}"
    img_filename = f"{crop_id}.png"
    img_path = settings.crops_dir / img_filename

    with fitz.open(str(src_path)) as doc:
        if page < 1 or page > len(doc):
            raise ValueError(f"페이지 범위 오류: 1~{len(doc)} (요청: {page})")
        pg = doc[page - 1]
        pw, ph = float(pg.rect.width), float(pg.rect.height)
        clip = fitz.Rect(x1 * pw, y1 * ph, x2 * pw, y2 * ph)
        pix = pg.get_pixmap(clip=clip, dpi=dpi, alpha=False)
        pix.save(str(img_path))
        width, height = int(pix.width), int(pix.height)

    now = utc_now_iso()
    norm_bbox = [round(x1, 5), round(y1, 5), round(x2, 5), round(y2, 5)]
    final_label = label.strip() or f"{doc_row['title']} p.{page} 크롭"

    db.execute(
        """
        INSERT INTO crops (
            crop_id, doc_id, page, block_id, bbox_json, label,
            image_path, width, height, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            crop_id,
            doc_id,
            page,
            block_id,
            json.dumps(norm_bbox),
            final_label,
            str(img_path),
            width,
            height,
            now,
        ),
    )

    return CropOut(
        crop_id=crop_id,
        doc_id=doc_id,
        doc_name=doc_row["title"] or doc_row["filename"],
        page=page,
        block_id=block_id,
        bbox=norm_bbox,
        label=final_label,
        image_url=f"/api/v1/pdf-tools/crops/{crop_id}/image",
        width=width,
        height=height,
        created_at=now,
    )


def extract_embedded_pdf_images(
    doc_id: str,
    page: int,
    max_images: int = 3,
    label_prefix: str = "",
) -> list[CropOut]:
    """
    Extract native embedded raster images from a PDF page via PyMuPDF `page.get_images()`
    (lossless image object extraction rather than page re-rasterization).
    Falls back to a clean 200DPI full-page capture if the page has no distinct embedded figures.
    """
    import io
    from PIL import Image

    db = get_db()
    settings = get_settings()
    settings.ensure_dirs()

    doc_row = db.fetchone(
        "SELECT doc_id, title, filename, file_path FROM documents WHERE doc_id = ?",
        (doc_id,),
    )
    if not doc_row:
        raise FileNotFoundError(f"문서를 찾을 수 없습니다: {doc_id}")
    src_path = Path(doc_row["file_path"])
    if not src_path.exists():
        raise FileNotFoundError(f"원본 PDF 파일이 없습니다: {src_path}")

    doc_title = doc_row["title"] or doc_row["filename"]
    results: list[CropOut] = []

    with fitz.open(str(src_path)) as doc:
        if page < 1 or page > len(doc):
            raise ValueError(f"페이지 범위 오류: 1~{len(doc)} (요청: {page})")
        pg = doc[page - 1]
        pw, ph = max(1.0, float(pg.rect.width)), max(1.0, float(pg.rect.height))
        imgs = pg.get_images(full=True)
        seen_xrefs: set[int] = set()

        for img_info in imgs:
            if len(results) >= max_images:
                break
            xref = int(img_info[0])
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            try:
                base = doc.extract_image(xref)
            except Exception:
                continue
            raw_bytes = base.get("image")
            w = int(base.get("width") or 0)
            h = int(base.get("height") or 0)
            if not raw_bytes or w < 100 or h < 70:
                continue

            # Resolve normalized bbox on the page if available
            rects = pg.get_image_rects(xref)
            if rects:
                r = rects[0]
                norm_bbox = [
                    round(max(0.0, min(1.0, r.x0 / pw)), 5),
                    round(max(0.0, min(1.0, r.y0 / ph)), 5),
                    round(max(0.0, min(1.0, r.x1 / pw)), 5),
                    round(max(0.0, min(1.0, r.y1 / ph)), 5),
                ]
            else:
                norm_bbox = [0.0, 0.0, 1.0, 1.0]

            crop_id = f"crp_{uuid.uuid4().hex[:12]}"
            img_path = settings.crops_dir / f"{crop_id}.png"
            try:
                with Image.open(io.BytesIO(raw_bytes)) as pil_img:
                    if pil_img.mode not in ("RGB", "RGBA"):
                        pil_img = pil_img.convert("RGB")
                    pil_img.save(str(img_path), format="PNG")
                    w, h = pil_img.size
            except Exception:
                continue

            now = utc_now_iso()
            lbl = (
                f"{label_prefix} #{len(results) + 1}".strip()
                if label_prefix
                else f"{doc_title} p.{page} 추출 이미지 #{len(results) + 1}"
            )
            db.execute(
                """
                INSERT INTO crops (
                    crop_id, doc_id, page, block_id, bbox_json, label,
                    image_path, width, height, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    crop_id,
                    doc_id,
                    page,
                    None,
                    json.dumps(norm_bbox),
                    lbl,
                    str(img_path),
                    w,
                    h,
                    now,
                ),
            )
            results.append(
                CropOut(
                    crop_id=crop_id,
                    doc_id=doc_id,
                    doc_name=doc_title,
                    page=page,
                    block_id=None,
                    bbox=norm_bbox,
                    label=lbl,
                    image_url=f"/api/v1/pdf-tools/crops/{crop_id}/image",
                    width=w,
                    height=h,
                    created_at=now,
                )
            )

    if not results:
        results.append(
            create_bbox_crop(
                doc_id=doc_id,
                page=page,
                bbox=[0.0, 0.0, 1.0, 1.0],
                block_id=None,
                label=label_prefix or f"{doc_title} p.{page} 페이지 캡쳐",
                dpi=200,
            )
        )
    return results
