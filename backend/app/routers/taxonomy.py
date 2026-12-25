from __future__ import annotations

import json
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ..db import get_db, utc_now_iso

router = APIRouter(prefix="/api/v1/taxonomy", tags=["taxonomy"])


class FolderCreateRequest(BaseModel):
    path: str = Field(min_length=1, max_length=120)


class FolderDeleteRequest(BaseModel):
    path: str = Field(min_length=1)


class TagCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=40)


def _clean_folder_path(raw: str) -> str:
    parts = [p.strip() for p in raw.strip().split("/") if p.strip()]
    return "/".join(parts)


@router.get("")
def get_taxonomy() -> dict:
    db = get_db()
    folder_set: set[str] = set()
    tag_set: set[str] = set()

    for r in db.fetchall("SELECT path FROM folders"):
        c = _clean_folder_path(r["path"])
        if c:
            folder_set.add(c)
    for r in db.fetchall("SELECT name FROM tags"):
        t = r["name"].strip()
        if t:
            tag_set.add(t)

    # Also include any folders/tags currently present on documents
    for d in db.fetchall("SELECT folder_path, tags_json FROM documents"):
        fp = _clean_folder_path(d.get("folder_path") or "")
        if fp:
            folder_set.add(fp)
        try:
            for t in json.loads(d.get("tags_json") or "[]"):
                ts = str(t).strip()
                if ts:
                    tag_set.add(ts)
        except Exception:
            pass

    return {
        "folders": sorted(folder_set),
        "tags": sorted(tag_set),
    }


@router.post("/folders")
def create_folder(req: FolderCreateRequest) -> dict:
    clean = _clean_folder_path(req.path)
    if not clean:
        raise HTTPException(status_code=400, detail="유효한 폴더 경로를 입력하세요.")
    db = get_db()
    db.execute(
        "INSERT OR IGNORE INTO folders (path, created_at) VALUES (?, ?)",
        (clean, utc_now_iso()),
    )
    return {"path": clean, "created": True}


@router.delete("/folders")
def delete_folder(req: FolderDeleteRequest) -> dict:
    clean = _clean_folder_path(req.path)
    if not clean:
        raise HTTPException(status_code=400, detail="삭제할 폴더 경로가 비어 있습니다.")
    db = get_db()
    parent = "/".join(clean.split("/")[:-1]) if "/" in clean else "미분류"

    with db.connection() as conn:
        # Delete exact folder and nested subfolders from folders table
        conn.execute(
            "DELETE FROM folders WHERE path = ? OR path LIKE ?",
            (clean, f"{clean}/%"),
        )
        # Reassign documents inside deleted folder safely (never delete user PDFs)
        rows = conn.execute(
            "SELECT doc_id, folder_path FROM documents WHERE folder_path = ? OR folder_path LIKE ?",
            (clean, f"{clean}/%"),
        ).fetchall()
        for r in rows:
            conn.execute(
                "UPDATE documents SET folder_path = ? WHERE doc_id = ?",
                (parent, r["doc_id"]),
            )
    return {"deleted": True, "path": clean, "reassigned_to": parent}


@router.post("/tags")
def create_tag(req: TagCreateRequest) -> dict:
    name = req.name.strip().lstrip("#")
    if not name:
        raise HTTPException(status_code=400, detail="유효한 태그 이름을 입력하세요.")
    db = get_db()
    db.execute(
        "INSERT OR IGNORE INTO tags (name, created_at) VALUES (?, ?)",
        (name, utc_now_iso()),
    )
    return {"name": name, "created": True}


@router.delete("/tags/{tag_name}")
def delete_tag(tag_name: str) -> dict:
    name = tag_name.strip().lstrip("#")
    if not name:
        raise HTTPException(status_code=400, detail="삭제할 태그가 비어 있습니다.")
    db = get_db()
    with db.connection() as conn:
        conn.execute("DELETE FROM tags WHERE name = ?", (name,))
        rows = conn.execute("SELECT doc_id, tags_json FROM documents").fetchall()
        for r in rows:
            try:
                cur_tags = json.loads(r["tags_json"] or "[]")
            except Exception:
                cur_tags = []
            if name in cur_tags:
                new_tags = [t for t in cur_tags if t != name]
                conn.execute(
                    "UPDATE documents SET tags_json = ? WHERE doc_id = ?",
                    (json.dumps(new_tags, ensure_ascii=False), r["doc_id"]),
                )
    return {"deleted": True, "name": name}
