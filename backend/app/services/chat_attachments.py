from __future__ import annotations

import base64
import io
import json
import mimetypes
import re
import uuid
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

import fitz
from fastapi import HTTPException

from ..config import get_settings
from ..db import get_db, utc_now_iso
from ..models import ChatAttachmentOut

MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_EXTRACTED_CHARS = 36_000
MAX_PDF_TEXT_PAGES = 30
MAX_PDF_VISUAL_PAGES = 4
SAFE_FILENAME_RE = re.compile(r"^[a-zA-Z0-9._-]+$")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
CODE_EXTS = {
    ".py", ".c", ".h", ".cpp", ".cc", ".hpp", ".java", ".js", ".jsx",
    ".ts", ".tsx", ".go", ".rs", ".sql", ".sh", ".bash", ".ps1",
    ".html", ".css", ".xml", ".yaml", ".yml", ".json", ".toml",
}
TEXT_EXTS = {".txt", ".md", ".markdown", ".csv", ".tsv", ".log", ".ini", ".cfg"}


def _decode_text_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp949", "euc-kr", "latin-1"):
        try:
            return raw.decode(enc)
        except Exception:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_docx_text(raw: bytes) -> str:
    """Lightweight stdlib DOCX text & table extractor (zero extra heavy dependencies)."""
    parts: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        if "word/document.xml" not in zf.namelist():
            return ""
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    for para in root.findall(".//w:p", ns):
        texts = [t.text for t in para.findall(".//w:t", ns) if t.text]
        line = "".join(texts).strip()
        if line:
            parts.append(line)
    return "\n".join(parts)[:MAX_EXTRACTED_CHARS]


def _extract_pdf_text_and_visuals(
    pdf_path: Path,
    attachment_id: str,
) -> tuple[int, str, list[str]]:
    """
    Extract text per page from an ad-hoc chat PDF AND render up to 4 diagram/circuit/scanned
    pages as crisp 150 DPI PNGs so multimodal LLMs can visually inspect figures/circuits directly.
    """
    settings = get_settings()
    text_parts: list[str] = []
    preview_rel_paths: list[str] = []
    total_chars = 0

    with fitz.open(str(pdf_path)) as doc:
        page_count = len(doc)
        visual_candidates: list[int] = []

        for idx in range(min(page_count, MAX_PDF_TEXT_PAGES)):
            page = doc[idx]
            pno = idx + 1
            raw_txt = (page.get_text("text") or "").strip()
            if raw_txt and total_chars < MAX_EXTRACTED_CHARS:
                remain = MAX_EXTRACTED_CHARS - total_chars
                snippet = raw_txt[:remain]
                text_parts.append(f"--- [첨부 PDF p.{pno}/{page_count}] ---\n{snippet}")
                total_chars += len(snippet)

            # Decide if page likely contains diagrams, logic circuits, or scanned content
            compact_len = len("".join(raw_txt.split()))
            img_count = len(page.get_images(full=False))
            try:
                draw_count = len(page.get_drawings())
            except Exception:
                draw_count = 0

            is_visual = compact_len < 120 or img_count > 0 or draw_count >= 18
            if is_visual and len(visual_candidates) < MAX_PDF_VISUAL_PAGES:
                visual_candidates.append(idx)

        # If PDF is short (<= 2 pages) and had no detected visual pages, still render page 1 if sparse
        if not visual_candidates and page_count <= 2 and total_chars < 600:
            visual_candidates = list(range(page_count))

        for idx in visual_candidates[:MAX_PDF_VISUAL_PAGES]:
            page = doc[idx]
            pix = page.get_pixmap(dpi=150, alpha=False)
            png_name = f"{attachment_id}_p{idx + 1}.png"
            out_path = settings.chat_attachments_dir / png_name
            pix.save(str(out_path))
            preview_rel_paths.append(png_name)

    extracted = "\n\n".join(text_parts)
    if page_count > MAX_PDF_TEXT_PAGES:
        extracted += f"\n\n[... 총 {page_count}쪽 중 앞 {MAX_PDF_TEXT_PAGES}쪽 텍스트 추출 완료]"
    return page_count, extracted, preview_rel_paths


def save_chat_attachment(
    filename: str,
    content_type: str | None,
    raw_bytes: bytes,
) -> ChatAttachmentOut:
    """
    Persist an ad-hoc ChatGPT/Gemini-style file attachment for Q&A ONLY (never added to the Library).
    Supports images, PDFs (with diagram page rendering), code files, text/markdown/csv/json, and DOCX.
    """
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="빈 파일은 첨부할 수 없습니다.")
    if len(raw_bytes) > MAX_ATTACHMENT_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"첨부 파일 크기가 최대 제한({MAX_ATTACHMENT_BYTES // (1024 * 1024)}MB)을 초과했습니다.",
        )

    orig_name = Path(filename or "attachment").name
    ext = Path(orig_name).suffix.lower()
    mime = (content_type or "").split(";")[0].strip().lower()
    if not mime or mime == "application/octet-stream":
        guessed, _ = mimetypes.guess_type(orig_name)
        mime = (guessed or "application/octet-stream").lower()

    if ext in IMAGE_EXTS or mime.startswith("image/"):
        kind = "image"
        save_ext = ".jpg" if ext in (".jpg", ".jpeg") or mime == "image/jpeg" else (ext or ".png")
        if not mime.startswith("image/"):
            mime = "image/jpeg" if save_ext == ".jpg" else f"image/{save_ext.lstrip('.')}"
    elif ext == ".pdf" or mime == "application/pdf":
        kind = "pdf"
        save_ext = ".pdf"
        mime = "application/pdf"
    elif ext == ".docx" or mime == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        kind = "docx"
        save_ext = ".docx"
        mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    elif ext in CODE_EXTS:
        kind = "code"
        save_ext = ext
        mime = "text/plain"
    elif ext in TEXT_EXTS or mime.startswith("text/"):
        kind = "text"
        save_ext = ext or ".txt"
        mime = "text/plain"
    else:
        raise HTTPException(
            status_code=400,
            detail=f"지원하지 않는 파일 형식입니다({ext or mime}). 이미지·PDF·DOCX·코드·텍스트 파일을 첨부할 수 있습니다.",
        )

    settings = get_settings()
    settings.ensure_dirs()

    attachment_id = f"att_{uuid.uuid4().hex[:12]}"
    stored_name = f"{attachment_id}{save_ext}"
    dest_path = settings.chat_attachments_dir / stored_name
    dest_path.write_bytes(raw_bytes)

    page_count = 0
    extracted_text = ""
    preview_images: list[str] = []

    try:
        if kind == "pdf":
            page_count, extracted_text, preview_images = _extract_pdf_text_and_visuals(
                dest_path, attachment_id
            )
        elif kind == "docx":
            extracted_text = _extract_docx_text(raw_bytes)
        elif kind == "code":
            decoded = _decode_text_bytes(raw_bytes)[:MAX_EXTRACTED_CHARS]
            numbered = "\n".join(
                f"{i + 1:4d} | {line}" for i, line in enumerate(decoded.splitlines())
            )
            extracted_text = numbered[:MAX_EXTRACTED_CHARS]
        elif kind == "text":
            extracted_text = _decode_text_bytes(raw_bytes)[:MAX_EXTRACTED_CHARS]
        elif kind == "image":
            preview_images = [stored_name]
    except HTTPException:
        dest_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"첨부 파일 분석에 실패했습니다: {exc}")

    now = utc_now_iso()
    db = get_db()
    db.execute(
        """
        INSERT INTO chat_attachments (
            attachment_id, filename, kind, mime_type, file_size, file_path,
            page_count, extracted_text, preview_images_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            attachment_id,
            orig_name,
            kind,
            mime,
            len(raw_bytes),
            str(dest_path),
            page_count,
            extracted_text,
            json.dumps(preview_images, ensure_ascii=False),
            now,
        ),
    )

    return ChatAttachmentOut(
        attachment_id=attachment_id,
        filename=orig_name,
        kind=kind,  # type: ignore[arg-type]
        mime_type=mime,
        file_size=len(raw_bytes),
        url=f"/api/v1/study/attachments/{stored_name}",
        page_count=page_count,
        text_chars=len(extracted_text),
        preview_image_count=len(preview_images),
    )


def load_attachments_for_qa(
    attachment_ids: list[str] | None,
) -> tuple[list[dict[str, Any]], str, list[str]]:
    """
    Resolve `attachment_ids` for a Q&A turn into:
      1) `attachment_metas`: serializable UI chip metadata stored on the user message
      2) `prompt_block`: extracted text/code content formatted cleanly for the LLM
      3) `image_data_urls`: base64 data URLs for image attachments + rendered PDF diagram pages
    """
    if not attachment_ids:
        return [], "", []

    settings = get_settings()
    db = get_db()
    metas: list[dict[str, Any]] = []
    text_sections: list[str] = []
    image_data_urls: list[str] = []

    seen: set[str] = set()
    for raw_id in attachment_ids[:6]:
        aid = (raw_id or "").strip()
        if not aid or aid in seen:
            continue
        seen.add(aid)
        row = db.fetchone("SELECT * FROM chat_attachments WHERE attachment_id = ?", (aid,))
        if not row:
            continue

        stored_name = Path(row["file_path"]).name
        url = f"/api/v1/study/attachments/{stored_name}"
        preview_list = json.loads(row["preview_images_json"] or "[]")
        metas.append(
            {
                "attachment_id": aid,
                "filename": row["filename"],
                "kind": row["kind"],
                "mime_type": row["mime_type"],
                "file_size": int(row["file_size"] or 0),
                "url": url,
                "page_count": int(row["page_count"] or 0),
            }
        )

        extracted = (row["extracted_text"] or "").strip()
        if extracted:
            kind_label = {
                "pdf": f"첨부 PDF ({row['page_count']}쪽)",
                "code": "첨부 코드",
                "docx": "첨부 DOCX 문서",
                "text": "첨부 텍스트",
            }.get(row["kind"], "첨부 파일")
            text_sections.append(
                f"### [{kind_label}: {row['filename']}]\n{extracted}"
            )

        # Load visual image bytes (either direct image attachment or rendered PDF diagram pages)
        for img_name in preview_list:
            if len(image_data_urls) >= 6:
                break
            img_path = settings.chat_attachments_dir / img_name
            if not img_path.is_file():
                continue
            try:
                raw_img = img_path.read_bytes()
                ext = img_path.suffix.lower()
                mime = {
                    ".png": "image/png",
                    ".jpg": "image/jpeg",
                    ".jpeg": "image/jpeg",
                    ".webp": "image/webp",
                    ".gif": "image/gif",
                }.get(ext, "image/png")
                b64 = base64.b64encode(raw_img).decode("ascii")
                image_data_urls.append(f"data:{mime};base64,{b64}")
            except Exception:
                continue

    prompt_block = ""
    if text_sections:
        prompt_block = (
            "### [사용자가 이번 질문에 직접 첨부한 파일 (임시 문제·코드·문서 — 자료함 미저장)]\n"
            + "\n\n---\n\n".join(text_sections)
        )
    return metas, prompt_block, image_data_urls
