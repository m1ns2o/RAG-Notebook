from __future__ import annotations

import json
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException

from ..db import get_db, utc_now_iso
from ..models import (
    NoteCreateRequest,
    NoteOut,
    NoteRevertResponse,
    NoteRevisionOut,
    NoteUpdateRequest,
)
from ..services.ingestion.pipeline import reindex_study_note
from ..services.note_actions import list_note_revisions, revert_note_revision
from ..services.verifier import verify_citations

router = APIRouter(prefix="/api/v1/notes", tags=["notes"])


def _default_tiptap_doc(title: str, md: str = "") -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {
            "type": "heading",
            "attrs": {"level": 1},
            "content": [{"type": "text", "text": title}],
        }
    ]
    if md.strip():
        for para in md.strip().split("\n\n"):
            txt = para.strip()
            if txt:
                content.append(
                    {
                        "type": "paragraph",
                        "content": [{"type": "text", "text": txt}],
                    }
                )
    else:
        content.append({"type": "paragraph"})
    return {"type": "doc", "content": content}


def _row_to_note(r: dict[str, Any]) -> NoteOut:
    return NoteOut(
        note_id=r["note_id"],
        title=r["title"],
        folder_path=r["folder_path"],
        subject=r["subject"],
        content_json=json.loads(r["content_json"] or "{}"),
        content_md=r["content_md"] or "",
        citations_map=json.loads(r["citations_json"] or "{}"),
        created_at=r["created_at"],
        updated_at=r["updated_at"],
    )


@router.get("", response_model=list[NoteOut])
def list_notes() -> list[NoteOut]:
    db = get_db()
    rows = db.fetchall("SELECT * FROM notes ORDER BY folder_path ASC, updated_at DESC")
    return [_row_to_note(r) for r in rows]


@router.post("", response_model=NoteOut)
def create_note(req: NoteCreateRequest) -> NoteOut:
    db = get_db()
    note_id = f"note_{uuid.uuid4().hex[:12]}"
    now = utc_now_iso()
    content_json = req.content_json or _default_tiptap_doc(req.title, req.content_md)

    db.execute(
        """
        INSERT INTO notes (
            note_id, title, folder_path, subject, content_json, content_md,
            citations_json, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            note_id,
            req.title.strip(),
            req.folder_path.strip() or "일반",
            req.subject,
            json.dumps(content_json, ensure_ascii=False),
            req.content_md,
            json.dumps(req.citations_map, ensure_ascii=False),
            now,
            now,
        ),
    )

    reindex_study_note(
        note_id=note_id,
        title=req.title.strip(),
        folder_path=req.folder_path.strip() or "일반",
        subject=req.subject,
        content_json=content_json,
        content_md=req.content_md,
        citations_map=req.citations_map,
    )

    row = db.fetchone("SELECT * FROM notes WHERE note_id = ?", (note_id,))
    return _row_to_note(row)


@router.get("/{note_id}", response_model=NoteOut)
def get_note(note_id: str) -> NoteOut:
    db = get_db()
    row = db.fetchone("SELECT * FROM notes WHERE note_id = ?", (note_id,))
    if not row:
        raise HTTPException(status_code=404, detail="단권화 노트를 찾을 수 없습니다.")
    return _row_to_note(row)


@router.put("/{note_id}", response_model=NoteOut)
def update_note(note_id: str, req: NoteUpdateRequest) -> NoteOut:
    """
    Update a Study Note while strictly preserving existing citation metadata
    (citations_map is merged rather than blindly overwritten so user text edits
    never lose original doc_id/page/block_id/bbox metadata).
    Automatically re-indexes the note into the unified RAG search corpus.
    """
    db = get_db()
    existing = db.fetchone("SELECT * FROM notes WHERE note_id = ?", (note_id,))
    if not existing:
        raise HTTPException(status_code=404, detail="단권화 노트를 찾을 수 없습니다.")

    title = req.title.strip() if req.title is not None else existing["title"]
    folder_path = (
        req.folder_path.strip() or "일반"
        if req.folder_path is not None
        else existing["folder_path"]
    )
    subject = req.subject if req.subject is not None else existing["subject"]
    content_json = (
        req.content_json
        if req.content_json is not None
        else json.loads(existing["content_json"] or "{}")
    )
    content_md = req.content_md if req.content_md is not None else existing["content_md"]

    # Preserve existing citation metadata entries while merging new/updated ones
    merged_citations = json.loads(existing["citations_json"] or "{}")
    if req.citations_map is not None:
        merged_citations.update(req.citations_map)

    now = utc_now_iso()
    db.execute(
        """
        UPDATE notes
        SET title = ?, folder_path = ?, subject = ?, content_json = ?,
            content_md = ?, citations_json = ?, updated_at = ?
        WHERE note_id = ?
        """,
        (
            title,
            folder_path,
            subject,
            json.dumps(content_json, ensure_ascii=False),
            content_md,
            json.dumps(merged_citations, ensure_ascii=False),
            now,
            note_id,
        ),
    )

    reindex_study_note(
        note_id=note_id,
        title=title,
        folder_path=folder_path,
        subject=subject,
        content_json=content_json,
        content_md=content_md,
        citations_map=merged_citations,
    )

    updated = db.fetchone("SELECT * FROM notes WHERE note_id = ?", (note_id,))
    return _row_to_note(updated)


@router.delete("/{note_id}")
def delete_note(note_id: str) -> dict:
    db = get_db()
    existing = db.fetchone("SELECT note_id FROM notes WHERE note_id = ?", (note_id,))
    if not existing:
        raise HTTPException(status_code=404, detail="단권화 노트를 찾을 수 없습니다.")
    db.delete_source_chunks("note", note_id)
    db.execute("DELETE FROM notes WHERE note_id = ?", (note_id,))
    return {"deleted": True, "note_id": note_id}


@router.post("/{note_id}/verify-citations")
def verify_note_citations(note_id: str) -> dict:
    db = get_db()
    existing = db.fetchone("SELECT citations_json FROM notes WHERE note_id = ?", (note_id,))
    if not existing:
        raise HTTPException(status_code=404, detail="단권화 노트를 찾을 수 없습니다.")
    cmap = json.loads(existing["citations_json"] or "{}")
    raw_list = [{"cite_id": k, **v} for k, v in cmap.items()]
    verified, has_mismatch, mismatch_count = verify_citations(raw_list)
    return {
        "note_id": note_id,
        "has_mismatch_warning": has_mismatch,
        "mismatch_count": mismatch_count,
        "citations": [c.model_dump() for c in verified],
    }


@router.get("/{note_id}/revisions", response_model=list[NoteRevisionOut])
def get_note_revisions(note_id: str) -> list[NoteRevisionOut]:
    rows = list_note_revisions(note_id)
    return [NoteRevisionOut(**r) for r in rows]


@router.post("/revisions/{revision_id}/revert", response_model=NoteRevertResponse)
def revert_revision(revision_id: str) -> NoteRevertResponse:
    try:
        res = revert_note_revision(revision_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return NoteRevertResponse(**res)
