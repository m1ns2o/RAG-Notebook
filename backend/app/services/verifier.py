from __future__ import annotations

import json
import re
from typing import Any

from rapidfuzz import fuzz

from ..db import get_db
from ..models import CitationRef


WS_PUNCT_RE = re.compile(r"[\s\.,;:!?\-\(\)\[\]\{\}\"'`~·•]+")


def _norm(text: str) -> str:
    return WS_PUNCT_RE.sub("", text or "").lower()


def _quote_match_score(quote: str, source_text: str) -> float:
    nq = _norm(quote)
    ns = _norm(source_text)
    if not nq or not ns:
        return 0.0
    if nq in ns:
        return 100.0
    if len(nq) >= 8:
        return float(fuzz.partial_ratio(nq, ns))
    return float(fuzz.ratio(nq, ns))


def verify_citations(
    raw_citations: list[dict[str, Any]],
) -> tuple[list[CitationRef], bool, int]:
    """
    Deterministically cross-check every LLM citation against authoritative local SQLite blocks/notes.
    - Resolves authoritative doc_id, doc_name, page, and normalized bbox from DB (never trusts LLM coords).
    - Scores quote match against target block; if partial/miss on target block, searches same-page blocks
      and auto-rebinds bbox if a stronger match exists on that page.
    - Flags mismatch (<60% or missing block/note) so the UI renders a clear hallucination warning.
    """
    db = get_db()
    verified_refs: list[CitationRef] = []
    mismatch_count = 0

    for idx, rc in enumerate(raw_citations):
        cite_id = str(rc.get("cite_id") or f"C{idx + 1}")
        source_kind = str(rc.get("source_kind") or "pdf")
        quote = str(rc.get("quote") or "").strip()
        block_id = rc.get("block_id")
        note_id = rc.get("note_id")

        # Branch A: Citation from Study Note (단권화 정리본)
        if source_kind == "note" or (note_id and not block_id):
            note_row = db.fetchone(
                "SELECT note_id, title, content_md, citations_json FROM notes WHERE note_id = ?",
                (note_id,),
            )
            if not note_row:
                mismatch_count += 1
                verified_refs.append(
                    CitationRef(
                        cite_id=cite_id,
                        source_kind="note",
                        note_id=note_id,
                        quote=quote,
                        verification_status="mismatch",
                        match_score=0.0,
                        verification_note="인용된 단권화 노트를 찾을 수 없습니다.",
                    )
                )
                continue

            # Check quote against note chunks & markdown
            note_chunks = db.fetchall(
                "SELECT heading_path, text, linked_citations_json FROM chunks WHERE source_kind = 'note' AND note_id = ?",
                (note_id,),
            )
            best_score = _quote_match_score(quote, note_row["content_md"])
            best_heading = rc.get("section_heading") or ""
            linked_pdfs: list[dict[str, Any]] = []
            for ch in note_chunks:
                sc = _quote_match_score(quote, ch["text"])
                if sc >= best_score:
                    best_score = sc
                    best_heading = ch["heading_path"]
                    linked_pdfs = json.loads(ch["linked_citations_json"] or "[]")

            if not linked_pdfs:
                cmap = json.loads(note_row["citations_json"] or "{}")
                linked_pdfs = [{"cite_id": k, **v} for k, v in list(cmap.items())[:3]]

            if best_score >= 85.0:
                status = "verified"
                vnote = "단권화 원문 일치 확인"
            elif best_score >= 60.0:
                status = "partial"
                vnote = f"단권화 부분 일치 ({best_score:.0f}%)"
            else:
                status = "mismatch"
                mismatch_count += 1
                vnote = f"단권화 원문과 인용구 불일치 ({best_score:.0f}%)"

            verified_refs.append(
                CitationRef(
                    cite_id=cite_id,
                    source_kind="note",
                    note_id=note_row["note_id"],
                    note_title=note_row["title"],
                    section_heading=best_heading,
                    quote=quote,
                    linked_pdf_citations=linked_pdfs,
                    verification_status=status,
                    match_score=round(best_score, 1),
                    verification_note=vnote,
                )
            )
            continue

        # Branch B: Citation from Original PDF Block
        blk_row = None
        if block_id:
            blk_row = db.fetchone(
                """
                SELECT b.block_id, b.doc_id, b.page, b.text,
                       b.bbox_x1, b.bbox_y1, b.bbox_x2, b.bbox_y2,
                       d.title AS doc_title, d.filename AS doc_filename
                FROM blocks b
                JOIN documents d ON d.doc_id = b.doc_id
                WHERE b.block_id = ?
                """,
                (block_id,),
            )

        if not blk_row:
            mismatch_count += 1
            verified_refs.append(
                CitationRef(
                    cite_id=cite_id,
                    source_kind="pdf",
                    doc_id=rc.get("doc_id"),
                    doc_name=rc.get("doc_name"),
                    page=rc.get("page"),
                    block_id=block_id,
                    quote=quote,
                    verification_status="mismatch",
                    match_score=0.0,
                    verification_note="지정된 block_id가 로컬 원문 DB에 존재하지 않습니다.",
                )
            )
            continue

        doc_id = blk_row["doc_id"]
        doc_name = blk_row["doc_title"] or blk_row["doc_filename"]
        page = int(blk_row["page"])
        bbox = (
            [
                float(blk_row["bbox_x1"]),
                float(blk_row["bbox_y1"]),
                float(blk_row["bbox_x2"]),
                float(blk_row["bbox_y2"]),
            ]
            if blk_row["bbox_x1"] is not None
            else None
        )
        matched_block_id = blk_row["block_id"]
        score = _quote_match_score(quote, blk_row["text"])
        vnote = "원문 블록 일치 확인"

        # If score < 85, check sibling blocks on the same page for auto-rebind
        if score < 85.0 and quote:
            page_blocks = db.fetchall(
                """
                SELECT block_id, text, bbox_x1, bbox_y1, bbox_x2, bbox_y2
                FROM blocks
                WHERE doc_id = ? AND page = ?
                """,
                (doc_id, page),
            )
            best_alt = None
            best_alt_score = score
            for pb in page_blocks:
                alt_score = _quote_match_score(quote, pb["text"])
                if alt_score > best_alt_score:
                    best_alt_score = alt_score
                    best_alt = pb

            if best_alt is not None and best_alt_score >= score + 10.0:
                score = best_alt_score
                matched_block_id = best_alt["block_id"]
                if best_alt["bbox_x1"] is not None:
                    bbox = [
                        float(best_alt["bbox_x1"]),
                        float(best_alt["bbox_y1"]),
                        float(best_alt["bbox_x2"]),
                        float(best_alt["bbox_y2"]),
                    ]
                vnote = f"동일 페이지 인접 블록으로 좌표 자동 보정 ({score:.0f}%)"

        if score >= 85.0:
            status = "verified"
        elif score >= 60.0:
            status = "partial"
            if vnote == "원문 블록 일치 확인":
                vnote = f"원문 부분 일치 ({score:.0f}%) — 원본 PDF 확인 권장"
        else:
            status = "mismatch"
            mismatch_count += 1
            vnote = f"원문 근거 불일치 ({score:.0f}%) — 원본 PDF에서 직접 확인 필요"

        verified_refs.append(
            CitationRef(
                cite_id=cite_id,
                source_kind="pdf",
                doc_id=doc_id,
                doc_name=doc_name,
                page=page,
                block_id=block_id,
                bbox=bbox,
                quote=quote,
                verification_status=status,
                match_score=round(score, 1),
                matched_block_id=matched_block_id,
                verification_note=vnote,
            )
        )

    return verified_refs, mismatch_count > 0, mismatch_count
