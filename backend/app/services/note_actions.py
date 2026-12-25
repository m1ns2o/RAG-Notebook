from __future__ import annotations

import json
import logging
import re
import uuid
from typing import Any

from ..db import get_db, utc_now_iso
from ..models import CitationRef, CropOut
from .ingestion.pipeline import reindex_study_note
from .pdf_ops import create_bbox_crop, extract_embedded_pdf_images

logger = logging.getLogger(__name__)


def _gen_cite_key() -> str:
    return f"c_{uuid.uuid4().hex[:8]}"


def _node_plain_text(node: dict[str, Any]) -> str:
    ntype = node.get("type")
    if ntype == "text":
        return str(node.get("text") or "")
    if ntype == "citationChip":
        attrs = node.get("attrs") or {}
        lbl = attrs.get("label") or f"{attrs.get('docName', 'PDF')} p.{attrs.get('page', '?')}"
        return f"[{lbl}]"
    if ntype == "cropCard":
        attrs = node.get("attrs") or {}
        return f"![{attrs.get('label', '이미지')}]({attrs.get('imageUrl', '')})"
    children = node.get("content")
    if isinstance(children, list):
        return "".join(_node_plain_text(ch) for ch in children if isinstance(ch, dict))
    return ""


def tiptap_to_markdown(doc: dict[str, Any]) -> str:
    """Serialize TipTap JSON doc cleanly to readable Markdown for search/export."""
    blocks = doc.get("content") if isinstance(doc, dict) else []
    if not isinstance(blocks, list):
        return ""
    lines: list[str] = []
    for node in blocks:
        if not isinstance(node, dict):
            continue
        ntype = node.get("type")
        if ntype == "heading":
            level = int((node.get("attrs") or {}).get("level") or 2)
            txt = _node_plain_text(node).strip()
            if txt:
                lines.append(f"{'#' * max(1, min(6, level))} {txt}")
        elif ntype == "cropCard":
            lines.append(_node_plain_text(node))
        elif ntype in ("bulletList", "orderedList"):
            items = node.get("content") or []
            item_lines: list[str] = []
            for idx, li in enumerate(items, start=1):
                if isinstance(li, dict):
                    prefix = f"{idx}. " if ntype == "orderedList" else "- "
                    txt = _node_plain_text(li).strip()
                    if txt:
                        item_lines.append(f"{prefix}{txt}")
            if item_lines:
                lines.append("\n".join(item_lines))
        else:
            txt = _node_plain_text(node).strip()
            if txt:
                lines.append(txt)
    return "\n\n".join(lines)


def extract_note_headings(content_json_or_str: dict[str, Any] | str | None) -> list[str]:
    if not content_json_or_str:
        return []
    if isinstance(content_json_or_str, str):
        try:
            doc = json.loads(content_json_or_str)
        except Exception:
            return []
    else:
        doc = content_json_or_str
    blocks = doc.get("content") if isinstance(doc, dict) else []
    if not isinstance(blocks, list):
        return []
    out: list[str] = []
    for node in blocks:
        if isinstance(node, dict) and node.get("type") == "heading":
            txt = _node_plain_text(node).strip()
            if txt:
                out.append(txt)
    return out


def _normalize_heading_key(text: str) -> str:
    return re.sub(r"[\s#:\-\.\(\)\[\]]+", "", (text or "").lower())


def _find_section_span(blocks: list[dict[str, Any]], target_heading: str) -> tuple[int, int] | None:
    """Locate [start_idx, end_idx) of a heading section in TipTap content blocks."""
    clean = (target_heading or "").strip()
    if not clean:
        return None
    norm_target = _normalize_heading_key(clean)
    low_target = clean.lower()

    best_idx: int | None = None
    best_level = 2

    # Pass 1: exact normalized match
    for i, node in enumerate(blocks):
        if isinstance(node, dict) and node.get("type") == "heading":
            txt = _node_plain_text(node).strip()
            if _normalize_heading_key(txt) == norm_target or txt.lower() == low_target:
                best_idx = i
                best_level = int((node.get("attrs") or {}).get("level") or 2)
                break

    # Pass 2: substring match
    if best_idx is None:
        for i, node in enumerate(blocks):
            if isinstance(node, dict) and node.get("type") == "heading":
                txt = _node_plain_text(node).strip()
                nt = _normalize_heading_key(txt)
                if norm_target and (norm_target in nt or nt in norm_target):
                    best_idx = i
                    best_level = int((node.get("attrs") or {}).get("level") or 2)
                    break

    if best_idx is None:
        return None

    end_idx = len(blocks)
    for j in range(best_idx + 1, len(blocks)):
        node = blocks[j]
        if isinstance(node, dict) and node.get("type") == "heading":
            lvl = int((node.get("attrs") or {}).get("level") or 2)
            if lvl <= best_level:
                end_idx = j
                break
    return best_idx, end_idx


def _replace_text_in_tiptap(
    node: dict[str, Any],
    find_text: str,
    replace_text: str,
) -> int:
    """Safely replace text inside TipTap text nodes without disturbing chips/cards/marks."""
    replaced = 0
    if node.get("type") == "text":
        txt = str(node.get("text") or "")
        if find_text in txt:
            count = txt.count(find_text)
            node["text"] = txt.replace(find_text, replace_text)
            return count
        # Whitespace-flexible fallback
        pattern = r"\s+".join(re.escape(part) for part in find_text.split())
        if pattern:
            new_txt, count = re.subn(pattern, lambda _: replace_text, txt)
            if count > 0:
                node["text"] = new_txt
                return count
        return 0

    children = node.get("content")
    if isinstance(children, list):
        for ch in children:
            if isinstance(ch, dict):
                replaced += _replace_text_in_tiptap(ch, find_text, replace_text)
    return replaced


def _create_note_revision(
    note_row: dict[str, Any],
    action_type: str,
    summary: str,
    created_new: bool,
) -> str:
    db = get_db()
    rev_id = f"rev_{uuid.uuid4().hex[:12]}"
    now = utc_now_iso()
    db.execute(
        """
        INSERT INTO note_revisions (
            revision_id, note_id, action_type, summary,
            title, folder_path, subject,
            content_json, content_md, citations_json,
            created_new, reverted_at, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
        """,
        (
            rev_id,
            note_row["note_id"],
            action_type,
            summary[:120],
            note_row["title"],
            note_row["folder_path"],
            note_row["subject"],
            note_row["content_json"] or '{"type":"doc","content":[]}',
            note_row["content_md"] or "",
            note_row["citations_json"] or "{}",
            1 if created_new else 0,
            now,
        ),
    )
    return rev_id


def list_note_revisions(note_id: str, limit: int = 20) -> list[dict[str, Any]]:
    db = get_db()
    rows = db.fetchall(
        """
        SELECT revision_id, note_id, action_type, summary, created_new, reverted_at, created_at
        FROM note_revisions
        WHERE note_id = ?
        ORDER BY created_at DESC
        LIMIT ?
        """,
        (note_id, limit),
    )
    return [
        {
            "revision_id": r["revision_id"],
            "note_id": r["note_id"],
            "action_type": r["action_type"],
            "summary": r["summary"],
            "created_new": bool(r["created_new"]),
            "reverted_at": r["reverted_at"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def revert_note_revision(revision_id: str) -> dict[str, Any]:
    db = get_db()
    rev = db.fetchone("SELECT * FROM note_revisions WHERE revision_id = ?", (revision_id,))
    if not rev:
        raise ValueError("해당 되돌리기 스냅샷을 찾을 수 없습니다.")

    if rev.get("reverted_at"):
        return {
            "reverted": True,
            "already_reverted": True,
            "revision_id": revision_id,
            "note_id": rev["note_id"],
            "note_title": rev["title"],
            "deleted_created_note": bool(rev["created_new"]),
        }

    note_id = rev["note_id"]
    now = utc_now_iso()
    deleted_created_note = False

    if rev["created_new"]:
        db.delete_source_chunks("note", note_id)
        db.execute("DELETE FROM notes WHERE note_id = ?", (note_id,))
        deleted_created_note = True
    else:
        existing = db.fetchone("SELECT note_id FROM notes WHERE note_id = ?", (note_id,))
        content_json = json.loads(rev["content_json"] or '{"type":"doc","content":[]}')
        citations_map = json.loads(rev["citations_json"] or "{}")
        if existing:
            db.execute(
                """
                UPDATE notes
                SET title = ?, folder_path = ?, subject = ?,
                    content_json = ?, content_md = ?, citations_json = ?, updated_at = ?
                WHERE note_id = ?
                """,
                (
                    rev["title"],
                    rev["folder_path"],
                    rev["subject"],
                    rev["content_json"],
                    rev["content_md"],
                    rev["citations_json"],
                    now,
                    note_id,
                ),
            )
        else:
            db.execute(
                """
                INSERT INTO notes (
                    note_id, title, folder_path, subject,
                    content_json, content_md, citations_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    note_id,
                    rev["title"],
                    rev["folder_path"],
                    rev["subject"],
                    rev["content_json"],
                    rev["content_md"],
                    rev["citations_json"],
                    rev["created_at"],
                    now,
                ),
            )
        reindex_study_note(
            note_id=note_id,
            title=rev["title"],
            folder_path=rev["folder_path"],
            subject=rev["subject"],
            content_json=content_json,
            content_md=rev["content_md"],
            citations_map=citations_map,
        )

    db.execute(
        "UPDATE note_revisions SET reverted_at = ? WHERE revision_id = ?",
        (now, revision_id),
    )

    # Sync any stored qa_messages referencing this revision_id so reload reflects reverted=True
    msg_rows = db.fetchall(
        "SELECT message_id, note_action_json FROM qa_messages WHERE note_action_json LIKE ?",
        (f"%{revision_id}%",),
    )
    for mr in msg_rows:
        try:
            payload = json.loads(mr["note_action_json"] or "{}")
            if payload.get("revision_id") == revision_id:
                payload["reverted"] = True
                db.execute(
                    "UPDATE qa_messages SET note_action_json = ? WHERE message_id = ?",
                    (json.dumps(payload, ensure_ascii=False), mr["message_id"]),
                )
        except Exception:
            pass

    return {
        "reverted": True,
        "already_reverted": False,
        "revision_id": revision_id,
        "note_id": note_id,
        "note_title": rev["title"],
        "deleted_created_note": deleted_created_note,
    }


def _resolve_doc_row(doc_ref: str) -> dict[str, Any] | None:
    db = get_db()
    clean = (doc_ref or "").strip()
    if not clean:
        return None
    exact = db.fetchone("SELECT doc_id, title, filename, page_count FROM documents WHERE doc_id = ?", (clean,))
    if exact:
        return exact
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
        for n in all_notes:
            if (n.get("title") or "").strip().lower() == low:
                return n, False
        for n in all_notes:
            nt = (n.get("title") or "").strip().lower()
            if low in nt or nt in low:
                return n, False

    if not create_if_missing and all_notes:
        return all_notes[0], False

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


def _build_section_blocks(
    heading: str,
    content_md_body: str,
    crops: list[CropOut],
    verified_citations: list[CitationRef],
    merged_citations: dict[str, Any],
    preserved_crop_nodes: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int]:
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

    if preserved_crop_nodes:
        new_blocks.extend(preserved_crop_nodes)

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

    return new_blocks, added_cite_count


def execute_chat_note_action(
    note_action: dict[str, Any] | None,
    verified_citations: list[CitationRef],
    fallback_answer_md: str,
    fallback_heading: str,
) -> dict[str, Any] | None:
    """
    Safely execute a natural-language Chat-to-Note action requested by the user:
      - Always saves a pre-edit revision snapshot (`note_revisions`) for 1-click Undo!
      - Supports:
          * append         : Append new section + citations + images (or create new note)
          * update_section : Replace only the matched heading section (preserves other sections & existing images)
          * replace_text   : Safe in-place text find/replace preserving citation chips & crop cards
          * delete_section : Remove only the matched heading section (restorable via Undo)
      - Re-indexes the updated Study Note into RAG immediately
    """
    if not isinstance(note_action, dict):
        return None
    if not note_action.get("should_save"):
        return None

    raw_op = str(note_action.get("operation") or "append").strip().lower()
    if raw_op not in ("append", "update_section", "replace_text", "delete_section"):
        raw_op = "append"

    target_note_id = note_action.get("target_note_id")
    target_note_title = note_action.get("target_note_title")
    # Editing existing notes should not silently create a blank note for delete/replace unless append
    create_if_missing = note_action.get("create_if_missing", raw_op == "append")

    if raw_op in ("delete_section", "replace_text"):
        # Verify note exists first
        note_row, created_new = _resolve_or_create_note(
            target_note_id=str(target_note_id) if target_note_id else None,
            target_note_title=str(target_note_title) if target_note_title else None,
            create_if_missing=False,
        )
        if created_new:
            # No notes existed at all; undo creation cleanly and bail out for delete/replace
            db = get_db()
            db.execute("DELETE FROM notes WHERE note_id = ?", (note_row["note_id"],))
            return None
    else:
        note_row, created_new = _resolve_or_create_note(
            target_note_id=str(target_note_id) if target_note_id else None,
            target_note_title=str(target_note_title) if target_note_title else None,
            create_if_missing=bool(create_if_missing),
        )

    prev_json = json.loads(note_row.get("content_json") or '{"type":"doc","content":[]}')
    if not isinstance(prev_json, dict) or prev_json.get("type") != "doc":
        prev_json = {"type": "doc", "content": []}
    prev_content = list(prev_json.get("content") or [])
    merged_citations = json.loads(note_row.get("citations_json") or "{}")

    heading = str(
        note_action.get("section_heading")
        or note_action.get("target_heading")
        or fallback_heading
        or "학습 정리 발췌"
    ).strip()[:80]
    target_heading = str(note_action.get("target_heading") or heading).strip()
    content_md_body = str(note_action.get("content_md") or fallback_answer_md or "").strip()

    raw_captures = note_action.get("image_captures") or []
    crops: list[CropOut] = []
    if raw_op != "delete_section" and isinstance(raw_captures, list) and raw_captures:
        crops = _execute_image_captures(raw_captures)

    applied_op = "create" if created_new else raw_op
    added_cite_count = 0
    next_content = list(prev_content)

    if raw_op == "delete_section":
        span = _find_section_span(prev_content, target_heading)
        if span is None:
            return None
        start_i, end_i = span
        next_content = [*prev_content[:start_i], *prev_content[end_i:]]
        applied_op = "delete_section"

    elif raw_op == "replace_text":
        find_text = str(note_action.get("find_text") or "").strip()
        replace_text = str(note_action.get("replace_text") or "")
        if find_text:
            working_doc = {"type": "doc", "content": json.loads(json.dumps(prev_content))}
            replaced_cnt = _replace_text_in_tiptap(working_doc, find_text, replace_text)
            if replaced_cnt > 0:
                next_content = working_doc["content"]
                heading = f"'{find_text[:24]}' → '{replace_text[:24]}'"
                applied_op = "replace_text"
            elif content_md_body:
                new_blocks, added_cite_count = _build_section_blocks(
                    heading, content_md_body, crops, verified_citations, merged_citations
                )
                next_content = [*prev_content, *new_blocks]
                applied_op = "append"
            else:
                return None
        elif content_md_body:
            new_blocks, added_cite_count = _build_section_blocks(
                heading, content_md_body, crops, verified_citations, merged_citations
            )
            next_content = [*prev_content, *new_blocks]
            applied_op = "append"
        else:
            return None

    elif raw_op == "update_section" and not created_new:
        span = _find_section_span(prev_content, target_heading)
        if span is not None:
            start_i, end_i = span
            # Preserve existing cropCards in that section unless new images explicitly replace them
            preserved_crops = (
                [
                    b
                    for b in prev_content[start_i:end_i]
                    if isinstance(b, dict) and b.get("type") == "cropCard"
                ]
                if not crops and not note_action.get("replace_images")
                else []
            )
            new_blocks, added_cite_count = _build_section_blocks(
                heading,
                content_md_body,
                crops,
                verified_citations,
                merged_citations,
                preserved_crop_nodes=preserved_crops,
            )
            next_content = [*prev_content[:start_i], *new_blocks, *prev_content[end_i:]]
            applied_op = "update_section"
        else:
            # Target heading not found -> safely append instead of overwriting anything
            new_blocks, added_cite_count = _build_section_blocks(
                heading, content_md_body, crops, verified_citations, merged_citations
            )
            next_content = [*prev_content, *new_blocks]
            applied_op = "append"

    else:
        # append (or newly created note)
        new_blocks, added_cite_count = _build_section_blocks(
            heading, content_md_body, crops, verified_citations, merged_citations
        )
        next_content = [*prev_content, *new_blocks]
        applied_op = "create" if created_new else "append"

    # Snapshot pre-edit state BEFORE mutating the note row
    revision_id = _create_note_revision(
        note_row=note_row,
        action_type=applied_op,
        summary=heading,
        created_new=created_new,
    )

    next_json = {"type": "doc", "content": next_content}
    next_md = tiptap_to_markdown(next_json)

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
        "operation": applied_op,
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
        "revision_id": revision_id,
        "reverted": False,
    }
