from __future__ import annotations

import base64
import io
import json
import mimetypes
import re
import struct
import uuid
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from typing import Any

import fitz
import olefile
from fastapi import HTTPException

from ..config import get_settings
from ..db import get_db, utc_now_iso
from ..models import ChatAttachmentOut

MAX_ATTACHMENT_BYTES = 100 * 1024 * 1024  # 100 MB
MAX_EXTRACTED_CHARS = 60_000
MAX_PDF_TEXT_PAGES = 50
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


def _extract_hwpx_text_and_images(
    raw: bytes,
    attachment_id: str,
) -> tuple[str, list[str]]:
    """
    Extract paragraphs/tables AND up to 4 embedded diagram images from Korean `.hwpx`
    (OWPML ZIP + XML standard used by Ministry of Education / KICE exam sheets).
    """
    settings = get_settings()
    parts: list[str] = []
    preview_images: list[str] = []

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        names = zf.namelist()
        section_files = sorted(
            [
                n
                for n in names
                if re.match(r"^Contents/section\d+\.xml$", n, re.IGNORECASE)
            ],
            key=lambda s: int(re.search(r"(\d+)", s).group(1)),  # type: ignore[union-attr]
        )
        for sec_name in section_files:
            try:
                root = ET.fromstring(zf.read(sec_name))
            except Exception:
                continue
            for elem in root.iter():
                local = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
                if local == "p":
                    line_chunks: list[str] = []
                    for sub in elem.iter():
                        sub_local = sub.tag.split("}")[-1] if "}" in sub.tag else sub.tag
                        if sub_local == "t" and sub.text:
                            line_chunks.append(sub.text)
                    line = "".join(line_chunks).strip()
                    if line:
                        parts.append(line)

        # Extract up to 4 embedded images from BinData/ so multimodal LLMs can see circuits/figures!
        bin_images = [
            n
            for n in names
            if n.lower().startswith("bindata/")
            and Path(n).suffix.lower() in IMAGE_EXTS
        ]
        for idx, img_name in enumerate(bin_images):
            if len(preview_images) >= MAX_PDF_VISUAL_PAGES:
                break
            try:
                img_bytes = zf.read(img_name)
                if len(img_bytes) < 2500:  # skip tiny decorative bullets/icons
                    continue
                ext = Path(img_name).suffix.lower()
                out_name = f"{attachment_id}_img{idx + 1}{ext}"
                (settings.chat_attachments_dir / out_name).write_bytes(img_bytes)
                preview_images.append(out_name)
            except Exception:
                continue

    return "\n".join(parts)[:MAX_EXTRACTED_CHARS], preview_images


# HWP 5.0 UTF-16LE extended control codes that occupy 8 uint16 units (16 bytes total)
_HWP_EXTENDED_CTRL_CODES = frozenset({1, 2, 3, 11, 12, 14, 15, 16, 17, 18, 21, 22, 23})


def _decode_hwp_para_text(payload: bytes) -> str:
    """Decode a single HWP 5.0 `HWPTAG_PARA_TEXT` (tag 67) UTF-16LE record cleanly."""
    chars: list[str] = []
    i = 0
    n = len(payload)
    while i + 1 < n:
        code = payload[i] | (payload[i + 1] << 8)
        if code in _HWP_EXTENDED_CTRL_CODES:
            i += 16  # 8 UTF-16 code units
            continue
        if code == 9:
            chars.append("\t")
        elif code in (10, 13):
            chars.append("\n")
        elif code == 24:
            chars.append("-")
        elif code in (30, 31):
            chars.append(" ")
        elif code >= 32:
            chars.append(chr(code))
        i += 2
    return "".join(chars).strip()


def _extract_hwp_text(raw: bytes) -> str:
    """
    Pure-Python HWP 5.0 (OLE2 Compound Binary) text extractor via `olefile`.
    Reads `BodyText/Section0..N` (tag 67 UTF-16LE records) with `PrvText` fallback.
    """
    if not olefile.isOleFile(io.BytesIO(raw)):
        raise HTTPException(
            status_code=400,
            detail="올바른 HWP 5.0 바이너리 파일이 아닙니다. 한글에서 HWPX 또는 PDF로 저장해 첨부해 주세요.",
        )

    paragraphs: list[str] = []
    with olefile.OleFileIO(io.BytesIO(raw)) as ole:
        is_compressed = False
        is_encrypted = False
        is_distributed = False
        if ole.exists("FileHeader"):
            hdr = ole.openstream("FileHeader").read()
            if len(hdr) >= 40:
                flags = struct.unpack_from("<I", hdr, 36)[0]
                is_compressed = bool(flags & 0x01)
                is_encrypted = bool(flags & 0x02)
                is_distributed = bool(flags & 0x04)

        if is_encrypted:
            raise HTTPException(
                status_code=400,
                detail="암호가 걸린 HWP 파일은 읽을 수 없습니다. 암호를 해제하거나 PDF/HWPX로 저장해 첨부해 주세요.",
            )

        if not is_distributed:
            sections = [
                entry
                for entry in ole.listdir()
                if len(entry) == 2
                and entry[0] == "BodyText"
                and entry[1].startswith("Section")
            ]
            sections.sort(
                key=lambda e: int(re.search(r"(\d+)", e[1]).group(1))
                if re.search(r"(\d+)", e[1])
                else 0
            )
            for entry in sections:
                stream_bytes = ole.openstream(entry).read()
                if is_compressed:
                    try:
                        data = zlib.decompress(stream_bytes, -15)
                    except Exception:
                        try:
                            data = zlib.decompress(stream_bytes)
                        except Exception:
                            continue
                else:
                    data = stream_bytes

                pos = 0
                dlen = len(data)
                while pos + 4 <= dlen:
                    rec_hdr = struct.unpack_from("<I", data, pos)[0]
                    pos += 4
                    tag_id = rec_hdr & 0x3FF
                    rec_size = (rec_hdr >> 20) & 0xFFF
                    if rec_size == 0xFFF:
                        if pos + 4 > dlen:
                            break
                        rec_size = struct.unpack_from("<I", data, pos)[0]
                        pos += 4
                    if pos + rec_size > dlen:
                        break
                    rec_payload = data[pos : pos + rec_size]
                    pos += rec_size
                    if tag_id == 67:  # HWPTAG_PARA_TEXT
                        txt = _decode_hwp_para_text(rec_payload)
                        if txt:
                            paragraphs.append(txt)
                            if sum(len(p) for p in paragraphs) >= MAX_EXTRACTED_CHARS:
                                break

        # Fallback to PrvText preview stream (also rescues some distribution-protected HWP files)
        if not paragraphs and ole.exists("PrvText"):
            prv = ole.openstream("PrvText").read()
            txt = prv.decode("utf-16le", errors="ignore").replace("\x00", "").strip()
            if txt:
                paragraphs.append(txt)

    if not paragraphs:
        raise HTTPException(
            status_code=400,
            detail="HWP 파일에서 텍스트를 추출하지 못했습니다(배포용 보호 문서이거나 구형 HWP 3.0 형식일 수 있습니다). PDF 또는 HWPX로 저장해 첨부해 주세요.",
        )
    return "\n".join(paragraphs)[:MAX_EXTRACTED_CHARS]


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


def _extract_hwp_hwpx_verified(
    file_path: Path,
    raw: bytes,
    kind: str,
    attachment_id: str,
) -> tuple[str, list[str]]:
    """
    Verified local pure-Python HWP/HWPX extractor (zero JVM, zero API cost):
      1) Primary: `hwp-hwpx-parser` (`TableStyle.MARKDOWN` + footnotes/endnotes/memos + embedded images)
      2) Secondary for HWPX: `python-hwpx` (`TextExtractor`) + `BinData/` image extraction
      3) Fallback: built-in OWPML XML / OLE2 `BodyText` + `PrvText` extractor
    """
    settings = get_settings()
    extracted_text = ""
    preview_images: list[str] = []

    # 1. Primary: hwp-hwpx-parser (supports both HWP 5.0 and HWPX with Markdown tables + notes + images)
    try:
        import hwp_hwpx_parser as hhp

        opts = hhp.ExtractOptions(
            table_style=hhp.TableStyle.MARKDOWN,
            include_empty_paragraphs=False,
        )
        with hhp.Reader(file_path) as reader:
            if getattr(reader, "is_encrypted", False):
                raise HTTPException(
                    status_code=400,
                    detail="암호가 걸린 한글(HWP/HWPX) 파일은 읽을 수 없습니다. 암호를 해제하거나 PDF로 저장해 첨부해 주세요.",
                )
            res = reader.extract_text_with_notes(opts)
            sections: list[str] = []
            body = (res.text or "").strip()
            if body:
                sections.append(body)

            footnotes = getattr(res, "footnotes", None) or []
            if footnotes:
                fn_lines = [
                    f"- [각주 {getattr(fn, 'number', i + 1)}] {getattr(fn, 'text', str(fn)).strip()}"
                    for i, fn in enumerate(footnotes)
                    if str(getattr(fn, "text", fn)).strip()
                ]
                if fn_lines:
                    sections.append("### 각주\n" + "\n".join(fn_lines))

            endnotes = getattr(res, "endnotes", None) or []
            if endnotes:
                en_lines = [
                    f"- [미주 {getattr(en, 'number', i + 1)}] {getattr(en, 'text', str(en)).strip()}"
                    for i, en in enumerate(endnotes)
                    if str(getattr(en, "text", en)).strip()
                ]
                if en_lines:
                    sections.append("### 미주\n" + "\n".join(en_lines))

            memos = getattr(res, "memos", None) or []
            if memos:
                memo_lines = [
                    f"- [메모] {getattr(mm, 'text', str(mm)).strip()}"
                    for mm in memos
                    if str(getattr(mm, "text", mm)).strip()
                ]
                if memo_lines:
                    sections.append("### 메모\n" + "\n".join(memo_lines))

            extracted_text = "\n\n".join(sections)[:MAX_EXTRACTED_CHARS]

            # Extract up to 4 embedded images from HWP/HWPX for multimodal diagram reading!
            try:
                raw_images = reader.get_images() or []
                for idx, img_obj in enumerate(raw_images):
                    if len(preview_images) >= MAX_PDF_VISUAL_PAGES:
                        break
                    img_bytes = getattr(img_obj, "data", None) or (
                        img_obj.get("data") if isinstance(img_obj, dict) else None
                    )
                    if not isinstance(img_bytes, (bytes, bytearray)) or len(img_bytes) < 2500:
                        continue
                    fname = str(
                        getattr(img_obj, "filename", None)
                        or getattr(img_obj, "name", None)
                        or (img_obj.get("filename") if isinstance(img_obj, dict) else "")
                        or f"img{idx + 1}.png"
                    )
                    ext = Path(fname).suffix.lower()
                    if ext not in IMAGE_EXTS:
                        # Infer PNG/JPEG from magic bytes
                        if bytes(img_bytes[:8]) == b"\x89PNG\r\n\x1a\n":
                            ext = ".png"
                        elif bytes(img_bytes[:2]) == b"\xff\xd8":
                            ext = ".jpg"
                        else:
                            continue
                    out_name = f"{attachment_id}_img{idx + 1}{ext}"
                    (settings.chat_attachments_dir / out_name).write_bytes(bytes(img_bytes))
                    preview_images.append(out_name)
            except Exception:
                pass
    except HTTPException:
        raise
    except Exception:
        extracted_text = ""

    # 2. Secondary for HWPX: python-hwpx (`TextExtractor`) + BinData image fallback
    if kind == "hwpx":
        if not extracted_text:
            try:
                from hwpx import TextExtractor

                with TextExtractor(file_path) as extractor:
                    extracted_text = (extractor.extract_text() or "").strip()[:MAX_EXTRACTED_CHARS]
            except Exception:
                extracted_text = ""

        if not extracted_text or not preview_images:
            fb_text, fb_imgs = _extract_hwpx_text_and_images(raw, attachment_id)
            if not extracted_text:
                extracted_text = fb_text
            if not preview_images:
                preview_images = fb_imgs
        return extracted_text, preview_images

    # 3. Fallback for HWP 5.0: built-in olefile BodyText + PrvText extractor
    if not extracted_text:
        extracted_text = _extract_hwp_text(raw)
    return extracted_text, preview_images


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
    elif ext == ".hwpx":
        kind = "hwpx"
        save_ext = ".hwpx"
        mime = "application/hwp+zip"
    elif ext == ".hwp":
        kind = "hwp"
        save_ext = ".hwp"
        mime = "application/x-hwp"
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
            detail=f"지원하지 않는 파일 형식입니다({ext or mime}). 이미지·PDF·HWP·HWPX·DOCX·코드·텍스트 파일을 첨부할 수 있습니다.",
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
        elif kind in ("hwpx", "hwp"):
            extracted_text, preview_images = _extract_hwp_hwpx_verified(
                dest_path, raw_bytes, kind, attachment_id
            )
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
                "hwpx": "첨부 HWPX 한글 문서",
                "hwp": "첨부 HWP 한글 문서",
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
