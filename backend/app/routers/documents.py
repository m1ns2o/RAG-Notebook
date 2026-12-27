from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Iterator

import fitz
from fastapi import (
    APIRouter,
    BackgroundTasks,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import StreamingResponse

from ..config import get_settings
from ..db import get_db, utc_now_iso
from ..models import (
    DocumentOut,
    DocumentUpdateRequest,
    OcrProviderType,
    ParseModeType,
    ParsedBlock,
    SubjectType,
)
from ..services.ingestion.classifier import classify_pdf_pages
from ..services.ingestion.pipeline import ingest_pdf_document

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])

RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


def _parse_tags_input(raw: str) -> list[str]:
    if not raw or not raw.strip():
        return []
    txt = raw.strip()
    if txt.startswith("["):
        try:
            arr = json.loads(txt)
            if isinstance(arr, list):
                return [str(t).strip() for t in arr if str(t).strip()]
        except Exception:
            pass
    seen: set[str] = set()
    out: list[str] = []
    for part in re.split(r"[,#/\n]+", txt):
        t = part.strip()
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _row_to_doc(r: dict) -> DocumentOut:
    raw_tags = r.get("tags_json") or "[]"
    try:
        tags = json.loads(raw_tags) if isinstance(raw_tags, str) else list(raw_tags)
    except Exception:
        tags = []
    return DocumentOut(
        doc_id=r["doc_id"],
        filename=r["filename"],
        title=r["title"],
        subject=r["subject"],
        folder_path=r.get("folder_path") or "일반",
        tags=[str(t) for t in tags if str(t).strip()],
        file_hash=r["file_hash"],
        file_size=int(r["file_size"]),
        page_count=int(r["page_count"]),
        status=r["status"],
        ocr_engine=r["ocr_engine"],
        digital_pages=int(r["digital_pages"]),
        ocr_pages=int(r["ocr_pages"]),
        error_message=r.get("error_message"),
        created_at=r["created_at"],
    )


def _iter_file_range(path: Path, start: int, end: int, chunk_size: int = 65536) -> Iterator[bytes]:
    with open(path, "rb") as f:
        f.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            data = f.read(min(chunk_size, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


@router.get("", response_model=list[DocumentOut])
def list_documents() -> list[DocumentOut]:
    db = get_db()
    rows = db.fetchall("SELECT * FROM documents ORDER BY created_at DESC")
    return [_row_to_doc(r) for r in rows]


@router.post("/upload", response_model=DocumentOut)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    title: str = Form(default=""),
    subject: SubjectType = Form(default="general"),
    folder_path: str = Form(default="일반"),
    tags: str = Form(default=""),
    parse_mode: ParseModeType = Form(default="auto"),
    ocr_provider: OcrProviderType | None = Form(default=None),
    run_sync: bool = Form(default=False),
) -> DocumentOut:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="PDF 파일(.pdf)만 업로드할 수 있습니다.")

    settings = get_settings()
    settings.ensure_dirs()
    db = get_db()

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="빈 파일입니다.")

    file_hash = hashlib.sha256(content).hexdigest()
    doc_id = f"doc_{uuid.uuid4().hex[:12]}"
    dest_path = settings.pdfs_dir / f"{doc_id}.pdf"
    dest_path.write_bytes(content)

    try:
        with fitz.open(str(dest_path)) as pdf:
            page_count = len(pdf)
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"유효한 PDF 파일이 아닙니다: {exc}")

    doc_title = title.strip() or Path(file.filename).stem
    doc_folder = folder_path.strip() or "일반"
    doc_tags = _parse_tags_input(tags)
    chosen_ocr = ocr_provider or settings.ocr_provider
    now = utc_now_iso()

    db.execute(
        """
        INSERT INTO documents (
            doc_id, filename, title, subject, folder_path, tags_json,
            file_path, file_hash, file_size,
            page_count, status, ocr_engine, digital_pages, ocr_pages, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, 0, 0, ?)
        """,
        (
            doc_id,
            file.filename,
            doc_title,
            subject,
            doc_folder,
            json.dumps(doc_tags, ensure_ascii=False),
            str(dest_path),
            file_hash,
            len(content),
            page_count,
            chosen_ocr,
            now,
        ),
    )

    if run_sync:
        await ingest_pdf_document(
            doc_id=doc_id,
            pdf_path=dest_path,
            title=doc_title,
            subject=subject,
            parse_mode=parse_mode,
            ocr_provider=chosen_ocr,
        )
    else:
        background_tasks.add_task(
            ingest_pdf_document,
            doc_id,
            dest_path,
            doc_title,
            subject,
            parse_mode,
            chosen_ocr,
        )

    row = db.fetchone("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
    return _row_to_doc(row)


@router.get("/{doc_id}", response_model=DocumentOut)
def get_document(doc_id: str) -> DocumentOut:
    db = get_db()
    row = db.fetchone("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
    if not row:
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")
    return _row_to_doc(row)


@router.patch("/{doc_id}", response_model=DocumentOut)
def update_document_meta(doc_id: str, req: DocumentUpdateRequest) -> DocumentOut:
    db = get_db()
    row = db.fetchone("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
    if not row:
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")
    title = req.title.strip() if req.title is not None and req.title.strip() else row["title"]
    subject = req.subject if req.subject is not None else row["subject"]
    folder_path = (
        req.folder_path.strip() or "일반"
        if req.folder_path is not None
        else (row.get("folder_path") or "일반")
    )
    tags_json = (
        json.dumps([t.strip() for t in req.tags if t.strip()], ensure_ascii=False)
        if req.tags is not None
        else (row.get("tags_json") or "[]")
    )
    db.execute(
        "UPDATE documents SET title = ?, subject = ?, folder_path = ?, tags_json = ? WHERE doc_id = ?",
        (title, subject, folder_path, tags_json, doc_id),
    )
    updated = db.fetchone("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
    return _row_to_doc(updated)


@router.get("/{doc_id}/classification")
def get_document_classification(doc_id: str) -> dict:
    db = get_db()
    row = db.fetchone("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
    if not row:
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")
    pdf_path = Path(row["file_path"])
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="원본 PDF 파일이 존재하지 않습니다.")
    items = classify_pdf_pages(pdf_path, mode="auto")
    return {
        "doc_id": doc_id,
        "page_count": len(items),
        "digital_pages": [c.page for c in items if c.route == "digital"],
        "ocr_pages": [c.page for c in items if c.route == "ocr"],
        "pages": [
            {
                "page": c.page,
                "route": c.route,
                "reason": c.reason,
                "char_count": c.char_count,
                "garble_ratio": c.garble_ratio,
                "image_coverage": c.image_coverage,
            }
            for c in items
        ],
    }


@router.post("/{doc_id}/reparse", response_model=DocumentOut)
async def reparse_document(
    doc_id: str,
    parse_mode: ParseModeType = Query(default="auto"),
    ocr_provider: OcrProviderType | None = Query(default=None),
) -> DocumentOut:
    db = get_db()
    row = db.fetchone("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
    if not row:
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")
    pdf_path = Path(row["file_path"])
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="원본 PDF 파일이 없습니다.")

    await ingest_pdf_document(
        doc_id=doc_id,
        pdf_path=pdf_path,
        title=row["title"],
        subject=row["subject"],
        parse_mode=parse_mode,
        ocr_provider=ocr_provider or row["ocr_engine"],
    )
    updated = db.fetchone("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
    return _row_to_doc(updated)


@router.delete("/{doc_id}")
def delete_document(doc_id: str) -> dict:
    db = get_db()
    row = db.fetchone("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
    if not row:
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")

    crops = db.fetchall("SELECT image_path FROM crops WHERE doc_id = ?", (doc_id,))
    for cr in crops:
        Path(cr["image_path"]).unlink(missing_ok=True)

    db.delete_source_chunks("pdf", doc_id)
    db.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
    Path(row["file_path"]).unlink(missing_ok=True)
    return {"deleted": True, "doc_id": doc_id}


@router.get("/{doc_id}/blocks", response_model=list[ParsedBlock])
def list_document_blocks(
    doc_id: str,
    page: int | None = Query(default=None, ge=1),
) -> list[ParsedBlock]:
    db = get_db()
    if page is not None:
        rows = db.fetchall(
            "SELECT * FROM blocks WHERE doc_id = ? AND page = ? ORDER BY block_index ASC",
            (doc_id, page),
        )
    else:
        rows = db.fetchall(
            "SELECT * FROM blocks WHERE doc_id = ? ORDER BY page ASC, block_index ASC",
            (doc_id,),
        )

    out: list[ParsedBlock] = []
    for r in rows:
        bbox = (
            [float(r["bbox_x1"]), float(r["bbox_y1"]), float(r["bbox_x2"]), float(r["bbox_y2"])]
            if r["bbox_x1"] is not None
            else None
        )
        out.append(
            ParsedBlock(
                block_id=r["block_id"],
                doc_id=r["doc_id"],
                page=int(r["page"]),
                text=r["text"],
                block_type=r["block_type"],
                bbox=bbox,
                parser_source=r["parser_source"],
                heading_path=r["heading_path"] or "",
                confidence=float(r["confidence"]),
                raw_label=r.get("raw_label"),
            )
        )
    return out


@router.api_route("/{doc_id}/file", methods=["GET", "HEAD"])
def stream_document_pdf(
    doc_id: str,
    request: Request,
    range_header: str | None = Header(default=None, alias="Range"),
    if_none_match: str | None = Header(default=None, alias="If-None-Match"),
):
    """
    Serve the original PDF with full GET/HEAD + HTTP Range (206 Partial Content), ETag,
    304 Not Modified, and X-File-SHA256 headers for both PDF.js streaming
    and future iPad native PDFKit local disk caching.
    """
    db = get_db()
    row = db.fetchone("SELECT file_path, file_hash, filename FROM documents WHERE doc_id = ?", (doc_id,))
    if not row:
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")

    pdf_path = Path(row["file_path"])
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="원본 PDF 파일이 존재하지 않습니다.")

    file_size = os.path.getsize(pdf_path)
    etag = f'"{row["file_hash"]}"'

    base_headers = {
        "Accept-Ranges": "bytes",
        "ETag": etag,
        "X-File-SHA256": row["file_hash"],
        "Cache-Control": "private, max-age=31536000, immutable",
        "Content-Disposition": f'inline; filename="{doc_id}.pdf"',
    }

    if request.method == "HEAD":
        return Response(
            status_code=200,
            media_type="application/pdf",
            headers={**base_headers, "Content-Length": str(file_size)},
        )

    if if_none_match and if_none_match.strip() == etag and not range_header:
        return Response(status_code=304, headers=base_headers)

    if range_header:
        m = RANGE_RE.match(range_header.strip())
        if not m:
            raise HTTPException(status_code=416, detail="유효하지 않은 Range 헤더입니다.")
        start_s, end_s = m.group(1), m.group(2)
        if start_s == "" and end_s == "":
            raise HTTPException(status_code=416, detail="빈 Range 헤더입니다.")

        if start_s == "":
            # Suffix range: bytes=-N
            suffix = int(end_s)
            start = max(0, file_size - suffix)
            end = file_size - 1
        else:
            start = int(start_s)
            end = int(end_s) if end_s else file_size - 1

        if start >= file_size or start > end:
            return Response(
                status_code=416,
                headers={"Content-Range": f"bytes */{file_size}", **base_headers},
            )
        end = min(end, file_size - 1)
        content_len = end - start + 1
        headers = {
            **base_headers,
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Content-Length": str(content_len),
        }
        return StreamingResponse(
            _iter_file_range(pdf_path, start, end),
            status_code=206,
            media_type="application/pdf",
            headers=headers,
        )

    headers = {**base_headers, "Content-Length": str(file_size)}
    return StreamingResponse(
        _iter_file_range(pdf_path, 0, file_size - 1),
        status_code=200,
        media_type="application/pdf",
        headers=headers,
    )
