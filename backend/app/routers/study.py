from __future__ import annotations

import json
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..config import get_settings
from ..db import get_db, utc_now_iso
from ..models import (
    CrossCheckResult,
    CrossVerifyRequest,
    PythonCheckResult,
    PythonVerifyRequest,
    QaRequest,
    QaResponse,
    QuizItem,
    QuizRequest,
    QuizResponse,
    SearchHit,
    SearchRequest,
    SummaryRequest,
    SummaryResponse,
)
from ..services.auditor import run_cross_model_audit
from ..services.llm_client import get_llm_client
from ..services.python_sandbox import run_python_verification
from ..services.retrieval.hybrid import get_retriever
from ..services.verifier import verify_citations

router = APIRouter(prefix="/api/v1/study", tags=["study"])


def _build_context_block_prompt(hits: list[SearchHit]) -> str:
    """
    Format retrieved PDF blocks & Study Note chunks with explicit authoritative IDs
    so the LLM cites exact block_ids / note_ids + verbatim quotes.
    """
    db = get_db()
    lines: list[str] = []
    seen_blocks: set[str] = set()

    for hit in hits:
        if hit.source_kind == "pdf":
            if hit.block_ids:
                ph = ",".join("?" * len(hit.block_ids))
                brows = db.fetchall(
                    f"""
                    SELECT block_id, page, block_type, text, heading_path
                    FROM blocks
                    WHERE block_id IN ({ph})
                    ORDER BY page ASC, block_index ASC
                    """,
                    tuple(hit.block_ids),
                )
                for b in brows:
                    bid = b["block_id"]
                    if bid in seen_blocks:
                        continue
                    seen_blocks.add(bid)
                    lines.append(
                        f"[PDF_BLOCK | block_id={bid} | doc={hit.title} | page={b['page']} | type={b['block_type']}]\n{b['text']}"
                    )
            else:
                lines.append(
                    f"[PDF_CHUNK | doc={hit.title} | page={hit.page}]\n{hit.text}"
                )
        else:
            lines.append(
                f"[STUDY_NOTE | note_id={hit.source_id} | title={hit.title} | section={hit.heading_path}]\n{hit.text}"
            )

    return "\n\n---\n\n".join(lines)


QA_SYSTEM_PROMPT = """당신은 임용시험 및 전공 시험 대비 원본 출처 중심 학습 튜터입니다.
질의응답, 원문 발췌 요약, 개념 비교표 작성, 실전 기입·서술형 퀴즈 출제 등 사용자의 모든 학습 요청을 반드시 아래 제공된 [참고 원문]에만 근거해 정확하고 구조화된 한국어로 작성하세요.

중요 규칙:
1. 모든 핵심 주장·개념·문항 해설 뒤에는 인용 마커 [C1], [C2] 등을 붙이고, JSON의 `citations` 배열에 정확한 출처를 기재하세요.
2. PDF 출처는 반드시 제공된 `block_id`를 그대로 적고, `quote`에는 해당 블록의 원문 문장을 토씨 하나 바꾸지 말고 그대로 발췌하세요.
3. 단권화 노트 출처는 `source_kind: "note"`, 제공된 `note_id`, 그리고 원문 발췌 `quote`를 기재하세요.
4. 제공된 근거에 없는 내용은 추측하지 말고 "제공된 자료에서 확인되지 않습니다"라고 명시하세요.
5. 질문이 알고리즘 추적, 코드 실행 결과, 진법/보수/IEEE-754 부동소수점, 서브넷/CIDR, 스케줄링/페이지 교체 등 계산·코드 검증을 포함하면, 스스로 검산할 수 있는 독립 실행형 Python 3 코드(`python_check_code`, 표준 라이브러리만 사용, 결과를 `print(...)` 출력)와 기대 결과(`expected_answer`)를 함께 작성하세요. 계산/코드 추적이 아니면 `python_check_code`는 빈 문자열 `""`로 두세요.

반드시 아래 JSON 스키마만 출력하세요:
{
  "answer_md": "마크다운 형식 답변 ([C1], [C2] 인용 포함)",
  "citations": [
    {
      "cite_id": "C1",
      "source_kind": "pdf",
      "block_id": "제공된 block_id",
      "note_id": null,
      "quote": "해당 원문에서 그대로 발췌한 핵심 구절"
    }
  ],
  "python_check_code": "",
  "expected_answer": ""
}
"""


QA_STREAM_SENTINEL = "<<<CITATIONS_JSON>>>"

QA_STREAM_SYSTEM_PROMPT = f"""당신은 임용시험 및 전공 시험 대비 원본 출처 중심 학습 튜터입니다.
질의응답, 원문 발췌 요약, 개념 비교표 작성, 실전 기입·서술형 퀴즈 출제 등 사용자의 모든 학습 요청을 반드시 아래 제공된 [참고 원문]에만 근거해 정확하고 구조화된 한국어 마크다운으로 작성하세요.

중요 규칙:
1. 먼저 사용자에게 보여줄 **마크다운 답변 본문만** 자연스럽게 바로 작성하세요 (JSON으로 감싸지 마세요).
2. 모든 핵심 주장·개념·문항 해설 뒤에는 인용 마커 [C1], [C2] 등을 붙이세요.
3. 제공된 근거에 없는 내용은 추측하지 말고 "제공된 자료에서 확인되지 않습니다"라고 명시하세요.
4. 마크다운 답변 작성이 완전히 끝나면 새 줄에 정확히 `{QA_STREAM_SENTINEL}` 한 줄을 출력하고, 그 다음 줄에 반드시 아래 JSON 객체만 출력하세요:
{{
  "citations": [
    {{
      "cite_id": "C1",
      "source_kind": "pdf",
      "block_id": "제공된 block_id",
      "note_id": null,
      "quote": "해당 원문에서 토씨 하나 바꾸지 않고 그대로 발췌한 핵심 구절"
    }}
  ],
  "python_check_code": "",
  "expected_answer": ""
}}
5. PDF 출처는 제공된 `block_id`를 그대로 적고, 단권화 노트 출처는 `source_kind: "note"`와 제공된 `note_id`를 기재하세요.
6. 질문이 알고리즘 추적, 코드 실행 결과, 진법/보수/IEEE-754 부동소수점, 서브넷/CIDR, 스케줄링/페이지 교체 등 계산·코드 검증을 포함하면 `python_check_code`(표준 라이브러리만 사용, 결과를 `print(...)` 출력)와 `expected_answer`를 작성하고, 아니면 빈 문자열 `""`로 두세요.
"""


class SessionRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.get("/sessions")
def list_sessions() -> list[dict[str, Any]]:
    db = get_db()
    return db.fetchall(
        """
        SELECT s.session_id, s.title, s.created_at, s.updated_at,
               (SELECT COUNT(*) FROM qa_messages m WHERE m.session_id = s.session_id) AS message_count
        FROM qa_sessions s
        ORDER BY s.updated_at DESC
        LIMIT 100
        """
    )


@router.patch("/sessions/{session_id}")
def rename_session(session_id: str, req: SessionRenameRequest) -> dict[str, Any]:
    db = get_db()
    existing = db.fetchone("SELECT * FROM qa_sessions WHERE session_id = ?", (session_id,))
    if not existing:
        raise HTTPException(status_code=404, detail="대화 세션을 찾을 수 없습니다.")
    clean_title = req.title.strip()
    if not clean_title:
        raise HTTPException(status_code=400, detail="대화 제목을 입력하세요.")
    now = utc_now_iso()
    db.execute(
        "UPDATE qa_sessions SET title = ?, updated_at = ? WHERE session_id = ?",
        (clean_title, now, session_id),
    )
    return {
        "session_id": session_id,
        "title": clean_title,
        "created_at": existing["created_at"],
        "updated_at": now,
    }


@router.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, Any]:
    db = get_db()
    existing = db.fetchone("SELECT session_id FROM qa_sessions WHERE session_id = ?", (session_id,))
    if not existing:
        raise HTTPException(status_code=404, detail="대화 세션을 찾을 수 없습니다.")
    db.execute("DELETE FROM qa_messages WHERE session_id = ?", (session_id,))
    db.execute("DELETE FROM qa_sessions WHERE session_id = ?", (session_id,))
    return {"deleted": True, "session_id": session_id}


@router.get("/sessions/{session_id}/messages")
def list_session_messages(session_id: str) -> list[dict[str, Any]]:
    db = get_db()
    rows = db.fetchall(
        "SELECT * FROM qa_messages WHERE session_id = ? ORDER BY created_at ASC",
        (session_id,),
    )
    out = []
    for r in rows:
        out.append(
            {
                "message_id": r["message_id"],
                "session_id": r["session_id"],
                "role": r["role"],
                "content_md": r["content_md"],
                "citations": json.loads(r["citations_json"] or "[]"),
                "python_check": json.loads(r["python_check_json"]) if r["python_check_json"] else None,
                "cross_check": json.loads(r["cross_check_json"]) if r.get("cross_check_json") else None,
                "has_mismatch_warning": bool(r["has_mismatch_warning"]),
                "model_used": r["model_used"],
                "created_at": r["created_at"],
            }
        )
    return out


@router.post("/qa", response_model=QaResponse)
async def ask_study_qa(req: QaRequest) -> QaResponse:
    db = get_db()
    retriever = get_retriever()
    search_res = retriever.search(
        SearchRequest(
            query=req.question,
            scope=req.scope,
            subject=req.subject,
            doc_ids=req.doc_ids,
            note_ids=req.note_ids,
            top_k=req.top_k,
            use_reranker=req.use_reranker,
        )
    )

    session_id = req.session_id or f"ses_{uuid.uuid4().hex[:12]}"
    now = utc_now_iso()
    if not db.fetchone("SELECT session_id FROM qa_sessions WHERE session_id = ?", (session_id,)):
        db.execute(
            "INSERT INTO qa_sessions (session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (session_id, req.question[:60], now, now),
        )
    else:
        db.execute("UPDATE qa_sessions SET updated_at = ? WHERE session_id = ?", (now, session_id))

    user_msg_id = f"msg_{uuid.uuid4().hex[:12]}"
    db.execute(
        """
        INSERT INTO qa_messages (message_id, session_id, role, content_md, created_at)
        VALUES (?, ?, 'user', ?, ?)
        """,
        (user_msg_id, session_id, req.question, now),
    )

    if not search_res.hits:
        empty_msg_id = f"msg_{uuid.uuid4().hex[:12]}"
        empty_text = "선택한 범위(참고자료/단권화)에서 관련 문서를 찾지 못했습니다. 먼저 PDF를 업로드하거나 검색 범위를 넓혀 보세요."
        db.execute(
            """
            INSERT INTO qa_messages (message_id, session_id, role, content_md, created_at)
            VALUES (?, ?, 'assistant', ?, ?)
            """,
            (empty_msg_id, session_id, empty_text, utc_now_iso()),
        )
        return QaResponse(
            session_id=session_id,
            message_id=empty_msg_id,
            answer_md=empty_text,
            citations=[],
            has_mismatch_warning=False,
            mismatch_count=0,
            retrieved_count=0,
            model_used="",
        )

    context_str = _build_context_block_prompt(search_res.hits)
    llm = get_llm_client()
    try:
        parsed, model_used = await llm.chat_json(
            messages=[
                {"role": "system", "content": QA_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"[참고 원문]\n{context_str}\n\n[질문]\n{req.question}",
                },
            ],
            temperature=0.15,
            model_override=req.llm_model,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    answer_md = str(parsed.get("answer_md") or "").strip()
    raw_cites = parsed.get("citations") or []
    verified_cites, has_mismatch, mismatch_count = verify_citations(raw_cites)

    py_result: PythonCheckResult | None = None
    py_code = str(parsed.get("python_check_code") or "").strip()
    expected = str(parsed.get("expected_answer") or "").strip() or None
    if req.enable_python_check and py_code:
        py_result = run_python_verification(py_code, expected_answer=expected)

    settings = get_settings()
    do_cross = (
        req.enable_cross_check
        if req.enable_cross_check is not None
        else settings.cross_verify_default
    )
    cross_result: CrossCheckResult | None = None
    if do_cross:
        cross_result = await run_cross_model_audit(
            question=req.question,
            answer_md=answer_md,
            context_str=context_str,
            citations=verified_cites,
            python_check=py_result,
            auditor_model=req.auditor_model,
        )

    asst_msg_id = f"msg_{uuid.uuid4().hex[:12]}"
    db.execute(
        """
        INSERT INTO qa_messages (
            message_id, session_id, role, content_md, citations_json,
            python_check_json, cross_check_json, has_mismatch_warning, model_used, created_at
        ) VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            asst_msg_id,
            session_id,
            answer_md,
            json.dumps([c.model_dump() for c in verified_cites], ensure_ascii=False),
            json.dumps(py_result.model_dump(), ensure_ascii=False) if py_result else None,
            json.dumps(cross_result.model_dump(), ensure_ascii=False) if cross_result else None,
            1 if has_mismatch else 0,
            model_used,
            utc_now_iso(),
        ),
    )

    return QaResponse(
        session_id=session_id,
        message_id=asst_msg_id,
        answer_md=answer_md,
        citations=verified_cites,
        has_mismatch_warning=has_mismatch,
        mismatch_count=mismatch_count,
        python_check=py_result,
        cross_check=cross_result,
        retrieved_count=len(search_res.hits),
        model_used=model_used,
    )


@router.post("/qa/stream")
async def stream_study_qa(req: QaRequest) -> StreamingResponse:
    """
    SSE streaming Q&A endpoint:
      1) Runs hybrid retrieval + Voyage rerank -> emits `status`
      2) Streams markdown answer tokens in real time (`delta`)
      3) Verifies citations + optional Python sandbox -> persists message -> emits `answer_done`
      4) Runs cross-model audit asynchronously -> updates DB -> emits `cross_check`
    """
    from ..services.llm_client import extract_json_object

    async def event_gen():
        db = get_db()
        settings = get_settings()
        try:
            yield _sse("status", {"stage": "retrieving", "message": "선택된 소스 탐색 및 리랭킹 중..."})

            retriever = get_retriever()
            search_res = retriever.search(
                SearchRequest(
                    query=req.question,
                    scope=req.scope,
                    subject=req.subject,
                    doc_ids=req.doc_ids,
                    note_ids=req.note_ids,
                    top_k=req.top_k,
                    use_reranker=req.use_reranker,
                )
            )

            session_id = req.session_id or f"ses_{uuid.uuid4().hex[:12]}"
            now = utc_now_iso()
            if not db.fetchone("SELECT session_id FROM qa_sessions WHERE session_id = ?", (session_id,)):
                db.execute(
                    "INSERT INTO qa_sessions (session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (session_id, req.question[:60], now, now),
                )
            else:
                db.execute("UPDATE qa_sessions SET updated_at = ? WHERE session_id = ?", (now, session_id))

            user_msg_id = f"msg_{uuid.uuid4().hex[:12]}"
            db.execute(
                """
                INSERT INTO qa_messages (message_id, session_id, role, content_md, created_at)
                VALUES (?, ?, 'user', ?, ?)
                """,
                (user_msg_id, session_id, req.question, now),
            )

            yield _sse(
                "session",
                {
                    "session_id": session_id,
                    "retrieved_count": len(search_res.hits),
                },
            )

            if not search_res.hits:
                empty_msg_id = f"msg_{uuid.uuid4().hex[:12]}"
                empty_text = "선택한 범위(참고자료/단권화)에서 관련 문서를 찾지 못했습니다. 먼저 PDF를 업로드하거나 검색 범위를 넓혀 보세요."
                db.execute(
                    """
                    INSERT INTO qa_messages (message_id, session_id, role, content_md, created_at)
                    VALUES (?, ?, 'assistant', ?, ?)
                    """,
                    (empty_msg_id, session_id, empty_text, utc_now_iso()),
                )
                yield _sse("delta", {"text": empty_text})
                yield _sse(
                    "answer_done",
                    {
                        "session_id": session_id,
                        "message_id": empty_msg_id,
                        "answer_md": empty_text,
                        "citations": [],
                        "python_check": None,
                        "has_mismatch_warning": False,
                        "mismatch_count": 0,
                        "retrieved_count": 0,
                        "model_used": "",
                        "cross_check_pending": False,
                    },
                )
                yield _sse("done", {"session_id": session_id, "message_id": empty_msg_id})
                return

            context_str = _build_context_block_prompt(search_res.hits)
            llm = get_llm_client()
            yield _sse("status", {"stage": "generating", "message": "근거 기반 답변 작성 중..."})

            full_raw = ""
            sent_answer_len = 0
            sentinel_seen = False
            model_used = str(req.llm_model or settings.openrouter_model)
            guard_len = len(QA_STREAM_SENTINEL) + 4

            async for ev in llm.stream_text(
                messages=[
                    {"role": "system", "content": QA_STREAM_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"[참고 원문]\n{context_str}\n\n[질문]\n{req.question}",
                    },
                ],
                temperature=0.15,
                model_override=req.llm_model,
            ):
                if ev["type"] == "done":
                    model_used = str(ev.get("model_used") or model_used)
                    continue
                delta_text = ev["text"]
                full_raw += delta_text
                if sentinel_seen:
                    continue
                idx = full_raw.find(QA_STREAM_SENTINEL)
                if idx != -1:
                    sentinel_seen = True
                    remaining = full_raw[sent_answer_len:idx]
                    if remaining:
                        yield _sse("delta", {"text": remaining})
                        sent_answer_len = idx
                else:
                    safe_end = max(sent_answer_len, len(full_raw) - guard_len)
                    if safe_end > sent_answer_len:
                        chunk_out = full_raw[sent_answer_len:safe_end]
                        yield _sse("delta", {"text": chunk_out})
                        sent_answer_len = safe_end

            meta_obj: dict[str, Any] = {}
            idx = full_raw.find(QA_STREAM_SENTINEL)
            if idx != -1:
                answer_md = full_raw[:idx].strip()
                if idx > sent_answer_len:
                    yield _sse("delta", {"text": full_raw[sent_answer_len:idx]})
                json_part = full_raw[idx + len(QA_STREAM_SENTINEL) :].strip()
                if json_part:
                    try:
                        meta_obj = extract_json_object(json_part)
                    except Exception:
                        meta_obj = {}
            else:
                if len(full_raw) > sent_answer_len:
                    yield _sse("delta", {"text": full_raw[sent_answer_len:]})
                answer_md = full_raw.strip()

            raw_cites = meta_obj.get("citations") or []
            verified_cites, has_mismatch, mismatch_count = verify_citations(raw_cites)

            py_result: PythonCheckResult | None = None
            py_code = str(meta_obj.get("python_check_code") or "").strip()
            expected = str(meta_obj.get("expected_answer") or "").strip() or None
            if req.enable_python_check and py_code:
                py_result = run_python_verification(py_code, expected_answer=expected)

            do_cross = (
                req.enable_cross_check
                if req.enable_cross_check is not None
                else settings.cross_verify_default
            )

            asst_msg_id = f"msg_{uuid.uuid4().hex[:12]}"
            db.execute(
                """
                INSERT INTO qa_messages (
                    message_id, session_id, role, content_md, citations_json,
                    python_check_json, cross_check_json, has_mismatch_warning, model_used, created_at
                ) VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    asst_msg_id,
                    session_id,
                    answer_md,
                    json.dumps([c.model_dump() for c in verified_cites], ensure_ascii=False),
                    json.dumps(py_result.model_dump(), ensure_ascii=False) if py_result else None,
                    None,
                    1 if has_mismatch else 0,
                    model_used,
                    utc_now_iso(),
                ),
            )

            yield _sse(
                "answer_done",
                {
                    "session_id": session_id,
                    "message_id": asst_msg_id,
                    "answer_md": answer_md,
                    "citations": [c.model_dump() for c in verified_cites],
                    "python_check": py_result.model_dump() if py_result else None,
                    "has_mismatch_warning": has_mismatch,
                    "mismatch_count": mismatch_count,
                    "retrieved_count": len(search_res.hits),
                    "model_used": model_used,
                    "cross_check_pending": bool(do_cross),
                },
            )

            if do_cross:
                chosen_auditor = (req.auditor_model or settings.openrouter_auditor_model).strip()
                yield _sse(
                    "status",
                    {
                        "stage": "auditing",
                        "auditor_model": chosen_auditor,
                        "message": f"이종 모델({chosen_auditor}) 교차 감수 중...",
                    },
                )
                cross_result = await run_cross_model_audit(
                    question=req.question,
                    answer_md=answer_md,
                    context_str=context_str,
                    citations=verified_cites,
                    python_check=py_result,
                    auditor_model=req.auditor_model,
                )
                db.execute(
                    "UPDATE qa_messages SET cross_check_json = ? WHERE message_id = ?",
                    (
                        json.dumps(cross_result.model_dump(), ensure_ascii=False),
                        asst_msg_id,
                    ),
                )
                yield _sse(
                    "cross_check",
                    {
                        "session_id": session_id,
                        "message_id": asst_msg_id,
                        "cross_check": cross_result.model_dump(),
                    },
                )

            yield _sse("done", {"session_id": session_id, "message_id": asst_msg_id})
        except Exception as exc:
            yield _sse("error", {"detail": str(exc)})

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


SUMMARY_SYSTEM_PROMPT = """당신은 임용시험 단권화 요약 전문가입니다.
제공된 [PDF 원문 블록]을 바탕으로 원문에 충실한 구조화 요약을 작성하세요.
모든 핵심 항목마다 [C1], [C2] 인용 마커를 붙이고 `citations` 배열에 정확한 `block_id`와 원문 그대로 발췌한 `quote`를 기재하세요.

출력 JSON 스키마:
{
  "title": "요약 제목",
  "summary_md": "마크다운 요약 ([C1] 인용 포함)",
  "citations": [
    {"cite_id": "C1", "source_kind": "pdf", "block_id": "제공된 block_id", "quote": "원문 그대로 발췌"}
  ]
}
"""


@router.post("/summary", response_model=SummaryResponse)
async def generate_summary(req: SummaryRequest) -> SummaryResponse:
    db = get_db()
    doc = db.fetchone("SELECT doc_id, title, filename FROM documents WHERE doc_id = ?", (req.doc_id,))
    if not doc:
        raise HTTPException(status_code=404, detail="문서를 찾을 수 없습니다.")

    if req.page_start is not None or req.page_end is not None:
        p1 = req.page_start or 1
        p2 = req.page_end or p1
        brows = db.fetchall(
            """
            SELECT block_id, page, block_type, text
            FROM blocks
            WHERE doc_id = ? AND page BETWEEN ? AND ?
            ORDER BY page ASC, block_index ASC
            LIMIT 80
            """,
            (req.doc_id, p1, p2),
        )
        context_str = "\n\n---\n\n".join(
            f"[PDF_BLOCK | block_id={b['block_id']} | doc={doc['title']} | page={b['page']} | type={b['block_type']}]\n{b['text']}"
            for b in brows
        )
    elif req.topic:
        hits = get_retriever().search(
            SearchRequest(query=req.topic, scope="pdf", doc_ids=[req.doc_id], top_k=10)
        ).hits
        context_str = _build_context_block_prompt(hits)
    else:
        brows = db.fetchall(
            """
            SELECT block_id, page, block_type, text
            FROM blocks
            WHERE doc_id = ?
            ORDER BY page ASC, block_index ASC
            LIMIT 60
            """,
            (req.doc_id,),
        )
        context_str = "\n\n---\n\n".join(
            f"[PDF_BLOCK | block_id={b['block_id']} | doc={doc['title']} | page={b['page']} | type={b['block_type']}]\n{b['text']}"
            for b in brows
        )

    if not context_str.strip():
        raise HTTPException(status_code=400, detail="요약할 파싱 블록이 없습니다.")

    style_guide = {
        "concept_outline": "핵심 개념·정의·절차를 계층적 불릿으로 단권화 정리",
        "comparison_table": "핵심 개념들의 차이점·장단점·적용 조건을 마크다운 비교표 중심으로 정리",
        "exam_points": "임용 기입형·서술형 출제 포인트, 함정 개념, 암기 키워드 중심으로 정리",
    }[req.style]

    llm = get_llm_client()
    try:
        parsed, model_used = await llm.chat_json(
            messages=[
                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"[요약 스타일]\n{style_guide}\n\n[주제 초점]\n{req.topic or '전체 핵심'}\n\n[PDF 원문 블록]\n{context_str}",
                },
            ],
            temperature=0.2,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    verified, has_mismatch, _ = verify_citations(parsed.get("citations") or [])
    return SummaryResponse(
        title=str(parsed.get("title") or f"{doc['title']} 원문 요약"),
        summary_md=str(parsed.get("summary_md") or ""),
        citations=verified,
        has_mismatch_warning=has_mismatch,
        model_used=model_used,
    )


QUIZ_SYSTEM_PROMPT = """당신은 정보·컴퓨터 전공 및 교육학 임용시험 출제위원입니다.
제공된 [참고 원문]만을 근거로 실전형 임용 퀴즈를 출제하세요.
각 문항은 모범답안, 채점 기준(rubric), 정확한 근거 인용(`block_id` 또는 `note_id` + 원문 `quote`)을 포함해야 합니다.
`code_trace` 또는 `calculation` 유형 문항은 정답 검증용 `python_check_code`와 `expected_answer`를 반드시 작성하세요.

출력 JSON 스키마:
{
  "items": [
    {
      "question_type": "fill_blank | essay | code_trace | calculation",
      "prompt": "문제 본문",
      "model_answer": "모범 답안",
      "rubric": ["채점 기준 1", "채점 기준 2"],
      "citations": [
        {"cite_id": "C1", "source_kind": "pdf", "block_id": "제공된 block_id", "note_id": null, "quote": "원문 발췌"}
      ],
      "python_check_code": "",
      "expected_answer": ""
    }
  ]
}
"""


@router.post("/quiz", response_model=QuizResponse)
async def generate_quiz(req: QuizRequest) -> QuizResponse:
    query = req.topic or "핵심 개념 정의 원리 알고리즘 비교"
    hits = get_retriever().search(
        SearchRequest(
            query=query,
            scope=req.scope,
            subject=req.subject,
            doc_ids=req.doc_ids,
            note_ids=req.note_ids,
            top_k=10,
        )
    ).hits

    if not hits:
        raise HTTPException(status_code=400, detail="퀴즈를 출제할 자료가 없습니다.")

    context_str = _build_context_block_prompt(hits)
    llm = get_llm_client()
    try:
        parsed, model_used = await llm.chat_json(
            messages=[
                {"role": "system", "content": QUIZ_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"출제 문항 수: {req.question_count}\n"
                        f"출제 유형: {', '.join(req.question_types)}\n"
                        f"주제: {req.topic or '핵심 단원 종합'}\n\n"
                        f"[참고 원문]\n{context_str}"
                    ),
                },
            ],
            temperature=0.3,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))

    quiz_items: list[QuizItem] = []
    any_mismatch = False
    for idx, raw_item in enumerate(parsed.get("items") or []):
        verified, has_mm, _ = verify_citations(raw_item.get("citations") or [])
        if has_mm:
            any_mismatch = True
        py_res: PythonCheckResult | None = None
        py_code = str(raw_item.get("python_check_code") or "").strip()
        exp = str(raw_item.get("expected_answer") or "").strip() or None
        if py_code:
            py_res = run_python_verification(py_code, expected_answer=exp)

        quiz_items.append(
            QuizItem(
                question_id=f"q_{idx + 1}_{uuid.uuid4().hex[:6]}",
                question_type=str(raw_item.get("question_type") or "essay"),
                prompt=str(raw_item.get("prompt") or ""),
                model_answer=str(raw_item.get("model_answer") or ""),
                rubric=[str(x) for x in (raw_item.get("rubric") or [])],
                citations=verified,
                python_check=py_res,
            )
        )

    return QuizResponse(
        items=quiz_items,
        has_mismatch_warning=any_mismatch,
        model_used=model_used,
    )


@router.post("/python-verify", response_model=PythonCheckResult)
def manual_python_verify(req: PythonVerifyRequest) -> PythonCheckResult:
    return run_python_verification(req.code, expected_answer=req.expected_answer)


@router.post("/cross-verify", response_model=CrossCheckResult)
async def manual_cross_verify(req: CrossVerifyRequest) -> CrossCheckResult:
    """Re-audit an existing Q&A answer with any chosen cross-family auditor model."""
    db = get_db()
    ctx_parts: list[str] = []
    for c in req.citations:
        if c.source_kind == "pdf" and (c.matched_block_id or c.block_id):
            bid = c.matched_block_id or c.block_id
            row = db.fetchone(
                "SELECT page, text FROM blocks WHERE block_id = ?", (bid,)
            )
            if row:
                ctx_parts.append(
                    f"[PDF_BLOCK | block_id={bid} | doc={c.doc_name} | page={row['page']}]\n{row['text']}"
                )
        elif c.source_kind == "note" and c.note_id:
            row = db.fetchone(
                "SELECT title, content_md FROM notes WHERE note_id = ?", (c.note_id,)
            )
            if row:
                ctx_parts.append(
                    f"[STUDY_NOTE | note_id={c.note_id} | title={row['title']}]\n{row['content_md'][:2000]}"
                )
    if not ctx_parts:
        hits = get_retriever().search(SearchRequest(query=req.question, scope="all", top_k=6)).hits
        ctx_parts.append(_build_context_block_prompt(hits))

    return await run_cross_model_audit(
        question=req.question,
        answer_md=req.answer_md,
        context_str="\n\n---\n\n".join(ctx_parts),
        citations=req.citations,
        python_check=req.python_check,
        auditor_model=req.auditor_model,
    )
