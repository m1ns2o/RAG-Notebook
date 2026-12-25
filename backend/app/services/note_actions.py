from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from ..db import get_db, utc_now_iso
from ..models import CitationRef, CropOut
from .ingestion.pipeline import reindex_study_note
from .pdf_ops import create_bbox_crop, extract_embedded_pdf_images

logger = logging.getLogger(__name__)


def _gen_cite_key() -> str:
    return f"c_{uuid.uuid4().hex[:8]}"


def _resolve_doc_row(doc_ref: str) -> dict[str, Any] | None:
    db = get_db()
    clean = (doc_ref or "").strip()
    if not clean:
        return None
    exact = db.fetchone("SELECT doc_id, title, filename, page_count FROM documents WHERE doc_id = ?", (clean,))
    if exact:
        return exact
    # Fallback: fuzzy title/filename match
    all_docs = db.fetchall("SELECT doc_id, title, filename, page_count FROM documents ORDER BY created_at DESC")
    low = clean.lower()
    for d in all_docs:
        t = (d.get("title") or "").lower()
        fn = (d.get("filename") or "").lower()
        if low in t or t in low or low in fn:
            return d
    return None


def _resolve_or_create_note(
    target_note_id: str | None,
    target_note_title: str | None,
    create_if_missing: bool = True,
) -> tuple[dict[str, Any], bool]:
    db = get_db()
    if target_note_id:
        row = db.fetchone("SELECT * FROM notes WHERE note_id = ?", (target_note_id.strip(),))
        if row:
            return row, False

    clean_title = (target_note_title or "").strip()
    all_notes = db.fetchall("SELECT * FROM notes ORDER BY updated_at DESC")
    if clean_title:
        low = clean_title.lower()
        # 1. Exact title match
        for n in all_notes:
            if (n.get("title") or "").strip().lower() == low:
                return n, False
        # 2. Substring match (e.g. "가족학" -> "가족학 핵심 단권화")
        for n in all_notes:
            nt = (n.get("title") or "").strip().lower()
            if low in nt or nt in low:
                return n, False

    if not create_if_missing and all_notes:
        return all_notes[0], False

    # Create a brand new Study Note cleanly
    new_id = f"note_{uuid.uuid4().hex[:12]}"
    title = clean_title or "새 단권화 정리본"
    now = utc_now_iso()
    empty_doc = {"type": "doc", "content": []}
    db.execute(
        """
        INSERT INTO notes (
            note_id, title, folder_path, subject, content_json, content_md,
            citations_json, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            new_id,
            title,
            "단권화",
            "general",
            json.dumps(empty_doc, ensure_ascii=False),
            "",
            "{}",
            now,
            now,
        ),
    )
    row = db.fetchone("SELECT * FROM notes WHERE note_id = ?", (new_id,))
    return row, True


def _execute_image_captures(raw_captures: list[dict[str, Any]]) -> list[CropOut]:
    db = get_db()
    crops: list[CropOut] = []

    for cap in raw_captures[:4]:
        if not isinstance(cap, dict):
            continue
        doc_row = _resolve_doc_row(str(cap.get("doc_id") or cap.get("doc_name") or ""))
        if not doc_row:
            continue
        doc_id = doc_row["doc_id"]
        max_p = max(1, int(doc_row.get("page_count") or 1))
        try:
            page = max(1, min(max_p, int(cap.get("page") or 1)))
        except (TypeError, ValueError):
            page = 1

        mode = str(cap.get("mode") or "page").strip().lower()
        label = str(cap.get("label") or "").strip()
        block_id = str(cap.get("block_id") or "").strip() or None

        try:
            if mode in ("embedded", "embedded_images", "extract_image", "image"):
                extracted = extract_embedded_pdf_images(
                    doc_id=doc_id,
                    page=page,
                    max_images=2,
                    label_prefix=label,
                )
                crops.extend(extracted)
            elif mode in ("block", "table", "figure"):
                bbox: list[float] | None = None
                if isinstance(cap.get("bbox"), list) and len(cap["bbox"]) == 4:
                    bbox = [float(v) for v in cap["bbox"]]
                elif block_id:
                    brow = db.fetchone(
                        "SELECT bbox_x1, bbox_y1, bbox_x2, bbox_y2, page FROM blocks WHERE block_id = ?",
                        (block_id,),
                    )
                    if brow and brow["bbox_x1"] is not None:
                        bbox = [
                            float(brow["bbox_x1"]),
                            float(brow["bbox_y1"]),
                            float(brow["bbox_x2"]),
                            float(brow["bbox_y2"]),
                        ]
                        page = int(brow["page"])
                if bbox is None:
                    # Auto-pick table/figure block on that page if available
                    brow = db.fetchone(
                        """
                        SELECT block_id, bbox_x1, bbox_y1, bbox_x2, bbox_y2
                        FROM blocks
                        WHERE doc_id = ? AND page = ? AND block_type IN ('table', 'figure', 'formula')
                          AND bbox_x1 IS NOT NULL
                        ORDER BY block_index ASC
                        LIMIT 1
                        """,
                        (doc_id, page),
                    )
                    if brow:
                        block_id = brow["block_id"]
                        bbox = [
                            float(brow["bbox_x1"]),
                            float(brow["bbox_y1"]),
                            float(brow["bbox_x2"]),
                            float(brow["bbox_y2"]),
                        ]
                if bbox is not None:
                    crops.append(
                        create_bbox_crop(
                            doc_id=doc_id,
                            page=page,
                            bbox=bbox,
                            block_id=block_id,
                            label=label or f"{doc_row['title']} p.{page} 영역 캡쳐",
                            dpi=300,
                        )
                    )
                else:
                    crops.append(
                        create_bbox_crop(
                            doc_id=doc_id,
                            page=page,
                            bbox=[0.0, 0.0, 1.0, 1.0],
                            block_id=None,
                            label=label or f"{doc_row['title']} p.{page} 페이지 캡쳐",
                            dpi=200,
                        )
                    )
            else:
                # mode == "page" (full page capture)
                crops.append(
                    create_bbox_crop(
                        doc_id=doc_id,
                        page=page,
                        bbox=[0.0, 0.0, 1.0, 1.0],
                        block_id=None,
                        label=label or f"{doc_row['title']} p.{page} 페이지 캡쳐",
                        dpi=200,
                    )
                )
        except Exception as exc:
            logger.warning("Chat image capture skipped (%s p.%s mode=%s): %s", doc_id, page, mode, exc)

    return crops


def execute_chat_note_action(
    note_action: dict[str, Any] | None,
    verified_citations: list[CitationRef],
    fallback_answer_md: str,
    fallback_heading: str,
) -> dict[str, Any] | None:
    """
    Safely execute a natural-language Chat-to-Note append action requested by the user:
      - Resolves existing Study Note (or creates a new one)
      - Optionally captures full PDF pages, table/figure bbox crops, or raw embedded PDF images
      - Appends TipTap blocks + citation chips + crop cards (append-only, never overwrites!)
      - Re-indexes the updated Study Note into RAG immediately
    """
    if not isinstance(note_action, dict):
        return None
    if not note_action.get("should_save"):
        return None

    target_note_id = note_action.get("target_note_id")
    target_note_title = note_action.get("target_note_title")
    create_if_missing = note_action.get("create_if_missing", True)

    note_row, created_new = _resolve_or_create_note(
        target_note_id=str(target_note_id) if target_note_id else None,
        target_note_title=str(target_note_title) if target_note_title else None,
        create_if_missing=bool(create_if_missing),
    )

    heading = str(note_action.get("section_heading") or fallback_heading or "학습 정리 발췌").strip()[:80]
    content_md_body = str(note_action.get("content_md") or fallback_answer_md or "").strip()
    raw_captures = note_action.get("image_captures") or []
    crops = _execute_image_captures(raw_captures if isinstance(raw_captures, list) else [])

    # Build TipTap blocks + merged citations_map
    prev_json = json.loads(note_row.get("content_json") or '{"type":"doc","content":[]}')
    if not isinstance(prev_json, dict) or prev_json.get("type") != "doc":
        prev_json = {"type": "doc", "content": []}
    prev_content = list(prev_json.get("content") or [])
    merged_citations = json.loads(note_row.get("citations_json") or "{}")

    new_blocks: list[dict[str, Any]] = [
        {
            "type": "heading",
            "attrs": {"level": 2},
            "content": [{"type": "text", "text": heading}],
        }
    ]

    for para in content_md_body.split("\n\n"):
        cleaned = para.strip()
        if cleaned:
            new_blocks.append({"type": "paragraph", "content": [{"type": "text", "text": cleaned}]})

    # Attach captured/extracted images as interactive CropCards
    md_extra_lines: list[str] = []
    for crop in crops:
        ckey = _gen_cite_key()
        merged_citations[ckey] = {
            "source_kind": "pdf",
            "doc_id": crop.doc_id,
            "doc_name": crop.doc_name,
            "page": crop.page,
            "block_id": crop.block_id,
            "bbox": crop.bbox,
            "quote": crop.label,
            "crop_id": crop.crop_id,
        }
        new_blocks.append(
            {
                "type": "cropCard",
                "attrs": {
                    "cropId": crop.crop_id,
                    "imageUrl": crop.image_url,
                    "label": crop.label,
                    "docId": crop.doc_id,
                    "docName": crop.doc_name,
                    "page": crop.page,
                    "bbox": crop.bbox,
                    "blockId": crop.block_id,
                    "citeId": ckey,
                },
            }
        )
        md_extra_lines.append(f"![{crop.label}]({crop.image_url})")

    # Attach verified PDF citations as clickable CitationChips
    cite_nodes: list[dict[str, Any]] = []
    added_cite_count = 0
    for c in verified_citations:
        if c.source_kind == "pdf" and c.doc_id and c.page:
            ckey = _gen_cite_key()
            merged_citations[ckey] = {
                "source_kind": "pdf",
                "doc_id": c.doc_id,
                "doc_name": c.doc_name,
                "page": c.page,
                "block_id": c.matched_block_id or c.block_id,
                "bbox": c.bbox,
                "quote": c.quote,
            }
            cite_nodes.append(
                {
                    "type": "citationChip",
                    "attrs": {
                        "citeId": ckey,
                        "docId": c.doc_id,
                        "docName": c.doc_name or "PDF",
                        "page": c.page,
                        "blockId": c.matched_block_id or c.block_id,
                        "bbox": c.bbox,
                        "quote": c.quote,
                        "label": f"{c.doc_name or 'PDF'} p.{c.page}",
                    },
                }
            )
            cite_nodes.append({"type": "text", "text": " "})
            added_cite_count += 1

    if cite_nodes:
        new_blocks.append(
            {
                "type": "paragraph",
                "content": [{"type": "text", "text": "출처: "}, *cite_nodes],
            }
        )

    next_json = {"type": "doc", "content": [*prev_content, *new_blocks]}
    section_md = f"## {heading}\n\n{content_md_body}"
    if md_extra_lines:
        section_md += "\n\n" + "\n".join(md_extra_lines)
    prev_md = (note_row.get("content_md") or "").strip()
    next_md = f"{prev_md}\n\n{section_md}".strip() if prev_md else section_md

    now = utc_now_iso()
    db = get_db()
    db.execute(
        """
        UPDATE notes
        SET content_json = ?, content_md = ?, citations_json = ?, updated_at = ?
        WHERE note_id = ?
        """,
        (
            json.dumps(next_json, ensure_ascii=False),
            next_md,
            json.dumps(merged_citations, ensure_ascii=False),
            now,
            note_row["note_id"],
        ),
    )

    reindex_study_note(
        note_id=note_row["note_id"],
        title=note_row["title"],
        folder_path=note_row["folder_path"],
        subject=note_row["subject"],
        content_json=next_json,
        content_md=next_md,
        citations_map=merged_citations,
    )

    return {
        "note_id": note_row["note_id"],
        "note_title": note_row["title"],
        "created_new": created_new,
        "section_heading": heading,
        "added_citations_count": added_cite_count,
        "added_images": [
            {
                "crop_id": cr.crop_id,
                "image_url": cr.image_url,
                "label": cr.label,
                "doc_id": cr.doc_id,
                "doc_name": cr.doc_name,
                "page": cr.page,
                "bbox": cr.bbox,
                "block_id": cr.block_id,
            }
            for cr in crops
        ],
    }
