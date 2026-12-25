"""
Seed real showcase data into data/study.db using the already-ingested `sample/` PDFs
so the user can immediately explore:
  1. Collapsible Folder Tree (가정교육/단권화, 가정교육/기출, 전공/컴퓨터구조, 전공/프로그래밍, 교육학)
  2. Collapsible Tag Tree (#가정교육, #단권화, #기출, #영양학, #가족학, #전공, #컴퓨터구조, #C, #Python, #교육학)
  3. Pre-loaded Showcase Chat Session with real verified citations [C1]~[C5] -> 1-click Right PDF jump + bbox highlight!
  4. Rich Showcase Study Note with clickable CitationChip nodes + table!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.db import get_db, utc_now_iso
from app.models import NoteCreateRequest
from app.routers.notes import create_note
from app.services.verifier import verify_citations


def pick_block(db, title_like: str, keyword: str | None = None):
    doc = db.fetchone(
        "SELECT doc_id, title FROM documents WHERE title LIKE ? ORDER BY created_at DESC LIMIT 1",
        (title_like,),
    )
    if not doc:
        return None
    if keyword:
        blk = db.fetchone(
            """
            SELECT block_id, page, text, bbox_x1, bbox_y1, bbox_x2, bbox_y2
            FROM blocks
            WHERE doc_id = ? AND text LIKE ? AND bbox_x1 IS NOT NULL
            ORDER BY page ASC, block_index ASC LIMIT 1
            """,
            (doc["doc_id"], f"%{keyword}%"),
        )
        if blk:
            return doc, blk
    blk = db.fetchone(
        """
        SELECT block_id, page, text, bbox_x1, bbox_y1, bbox_x2, bbox_y2
        FROM blocks
        WHERE doc_id = ? AND length(text) > 25 AND bbox_x1 IS NOT NULL
        ORDER BY page ASC, block_index ASC LIMIT 1
        """,
        (doc["doc_id"],),
    )
    return (doc, blk) if blk else None


def main() -> None:
    db = get_db()
    now = utc_now_iso()

    # 1. Seed default folders & tags taxonomy
    for fp in [
        "가정교육/단권화",
        "가정교육/기출",
        "전공/컴퓨터구조",
        "전공/프로그래밍",
        "교육학",
    ]:
        db.execute("INSERT OR IGNORE INTO folders (path, created_at) VALUES (?, ?)", (fp, now))

    for tg in [
        "가정교육",
        "단권화",
        "기출",
        "영양학",
        "가족학",
        "스캔OCR",
        "전공",
        "컴퓨터구조",
        "C",
        "Python",
        "교육학",
    ]:
        db.execute("INSERT OR IGNORE INTO tags (name, created_at) VALUES (?, ?)", (tg, now))

    # 2. Pick real blocks across all 4 ingested sample PDFs
    b_exam = pick_block(db, "%2015-2021%", "영양섭취기준")
    b_exam2 = pick_block(db, "%2015-2021%", "충분섭취량")
    b_nutri = pick_block(db, "%영양학 단권화%", "단백질") or pick_block(db, "%영양학 단권화%")
    b_fam = pick_block(db, "%가족학 단권화%", "가족") or pick_block(db, "%가족학 단권화%")
    b_scan = pick_block(db, "%2023 겨울%", "데일") or pick_block(db, "%2023 겨울%")

    raw_cites = []
    cite_entries = [
        ("C1", b_exam),
        ("C2", b_exam2),
        ("C3", b_nutri),
        ("C4", b_fam),
        ("C5", b_scan),
    ]
    for cid, pair in cite_entries:
        if not pair:
            continue
        doc, blk = pair
        quote = " ".join(blk["text"].split())[:110]
        raw_cites.append(
            {
                "cite_id": cid,
                "source_kind": "pdf",
                "block_id": blk["block_id"],
                "quote": quote,
            }
        )

    verified_cites, has_mm, _ = verify_citations(raw_cites)

    # 3. Create / Refresh Showcase Chat Session
    ses_id = "ses_demo_source_explore"
    db.execute("DELETE FROM qa_sessions WHERE session_id = ?", (ses_id,))
    db.execute(
        "INSERT INTO qa_sessions (session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
        (ses_id, "[예시] 기출·단권화 원문 출처 탐색 체험", now, now),
    )

    user_q = (
        "업로드된 영양학·가족학 단권화와 기출(디지털·스캔 OCR) 자료에서 핵심 출제 포인트를 "
        "원문 출처와 함께 정리해줘."
    )
    demo_md = (
        "### 자료별 핵심 출제 포인트 (원문 출처 클릭 → 우측 PDF 점프 체험)\n\n"
        "아래 문장 속 **`[C1]`~`[C5]` 출처 칩**을 클릭하면 우측 **출처 PDF 뷰어**가 자동으로 펼쳐지며, "
        "해당 문서의 정확한 페이지로 이동해 원문 영역이 하이라이트됩니다.\n\n"
        "- **기출 반복 핵심 (영양섭취기준):** 2015~2021 기출에서 영양섭취기준 4가지 서술 문항이 반복 출제되었고 [C1], "
        "충분섭취량과 제정 영양소 2가지를 묻는 세부 문항도 등장했습니다 [C2].\n"
        "- **영양학 단권화 정리:** 디지털 단권화 PDF의 핵심 영양소 개념 구절을 `PyMuPDF` 무료 파싱과 정규화 좌표로 바로 추적할 수 있습니다 [C3].\n"
        "- **가족학 단권화 정리:** 가족학 핵심 이론 구절 역시 정확한 페이지·문단 좌표로 즉시 확인 가능합니다 [C4].\n"
        "- **스캔 기출 PDF (`GLM-OCR`):** 텍스트 레이어가 없는 2023 겨울 스캔 기출도 `GLM-OCR` `bbox_2d` 좌표로 원본 이미지 위 해당 문제 위치를 강조합니다 [C5].\n\n"
        "| 구분 | 출처 문서 | 파싱 방식 | 확인 포인트 |\n"
        "| --- | --- | --- | --- |\n"
        "| 기출 (디지털) | 2015-2021 졸업시험 기출 | PyMuPDF (무료) | 영양섭취기준 4가지 · 충분섭취량 [C1] [C2] |\n"
        "| 단권화 (디지털) | 영양학 / 가족학 단권화 | PyMuPDF (무료) | 원문 문단 단위 bbox 하이라이트 [C3] [C4] |\n"
        "| 기출 (스캔) | 2023 겨울 졸업시험 기출 | GLM-OCR (`bbox_2d`) | 스캔 이미지 위 문제 위치 강조 [C5] |"
    )

    cross_check_demo = {
        "executed": True,
        "auditor_model": "z-ai/glm-5.3-flash",
        "verdict": "pass",
        "summary": "5건의 인용([C1]~[C5]) 모두 디지털·스캔 원본 PDF 블록과 정확히 일치하며, 개념 왜곡이나 오개념이 없습니다.",
        "issues": [],
        "corrected_points": [],
    }

    db.execute(
        "INSERT INTO qa_messages (message_id, session_id, role, content_md, created_at) VALUES (?, ?, 'user', ?, ?)",
        ("msg_demo_u1", ses_id, user_q, now),
    )
    db.execute(
        """
        INSERT INTO qa_messages (
            message_id, session_id, role, content_md, citations_json,
            cross_check_json, has_mismatch_warning, model_used, created_at
        ) VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?, ?)
        """,
        (
            "msg_demo_a1",
            ses_id,
            demo_md,
            json.dumps([c.model_dump() for c in verified_cites], ensure_ascii=False),
            json.dumps(cross_check_demo, ensure_ascii=False),
            1 if has_mm else 0,
            "deepseek/deepseek-v4.1-flash",
            now,
        ),
    )

    # 4. Create / Refresh Showcase Study Note with multiple clickable CitationChip nodes
    existing = db.fetchall("SELECT note_id FROM notes WHERE title LIKE '%출처 점프 체험%'")
    for ex in existing:
        db.delete_source_chunks("note", ex["note_id"])
        db.execute("DELETE FROM notes WHERE note_id = ?", (ex["note_id"],))

    if verified_cites:
        cmap = {}
        para_items = []
        for idx, c in enumerate(verified_cites[:4], start=1):
            ck = f"c_demo_{idx}"
            cmap[ck] = {
                "source_kind": "pdf",
                "doc_id": c.doc_id,
                "doc_name": c.doc_name,
                "page": c.page,
                "block_id": c.matched_block_id or c.block_id,
                "bbox": c.bbox,
                "quote": c.quote,
            }
            para_items.append(
                {
                    "type": "paragraph",
                    "content": [
                        {"type": "text", "text": f"{idx}. {c.quote[:70]}... "},
                        {
                            "type": "citationChip",
                            "attrs": {
                                "citeId": ck,
                                "docId": c.doc_id,
                                "docName": c.doc_name,
                                "page": c.page,
                                "blockId": c.matched_block_id or c.block_id,
                                "bbox": c.bbox,
                                "quote": c.quote,
                                "label": f"{c.doc_name} p.{c.page}",
                            },
                        },
                    ],
                }
            )

        create_note(
            NoteCreateRequest(
                title="[예시] 가정교과 단권화 · 출처 점프 체험",
                folder_path="가정교육/단권화",
                subject="general",
                content_json={
                    "type": "doc",
                    "content": [
                        {
                            "type": "heading",
                            "attrs": {"level": 1},
                            "content": [{"type": "text", "text": "가정교과 핵심 단권화 (출처 점프 예시)"}],
                        },
                        {
                            "type": "paragraph",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "문장을 자유롭게 편집해도 아래 출처 칩의 페이지·bbox 메타데이터는 그대로 유지됩니다. 칩을 클릭하면 우측에 원본 PDF가 열립니다.",
                                }
                            ],
                        },
                        *para_items,
                    ],
                },
                content_md="# 가정교과 핵심 단권화 (출처 점프 예시)\n" + "\n".join(c.quote for c in verified_cites[:4]),
                citations_map=cmap,
            )
        )

    print(
        json.dumps(
            {
                "seeded": True,
                "showcase_session": ses_id,
                "verified_citations": len(verified_cites),
                "has_mismatch": has_mm,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
