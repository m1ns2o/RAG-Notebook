from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import uuid
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..config import get_settings
from ..db import get_db, utc_now_iso
from ..models import (
    ChatAttachmentOut,
    CrossCheckResult,
    CrossVerifyRequest,
    NoteActionResult,
    PythonCheckResult,
    PythonVerifyRequest,
    QaRequest,
    QaResponse,
    QuizItem,
    QuizRequest,
    QuizResponse,
    RetrievalTrace,
    SearchHit,
    SearchRequest,
    SearchResponse,
    SummaryRequest,
    SummaryResponse,
    TokenUsageOut,
)
from ..services.auditor import generate_independent_claims, run_cross_model_audit
from ..services.chat_attachments import load_attachments_for_qa, save_chat_attachment
from ..services.llm_client import OpenRouterClient, build_user_message_content, get_llm_client
from ..services.note_actions import execute_chat_note_action, extract_note_headings
from ..services.python_sandbox import run_python_verification
from ..services.retrieval.agentic import get_agentic_retriever
from ..services.retrieval.hybrid import get_retriever
from ..services.study_agent import StudyAgentDeps, run_study_agent_qa, stream_study_agent_qa
from ..services.verifier import verify_citations

router = APIRouter(prefix="/api/v1/study", tags=["study"])
logger = logging.getLogger(__name__)


def _is_llm_stream_mocked() -> bool:
    return getattr(OpenRouterClient.stream_text, "__module__", "") != "app.services.llm_client"


def _is_llm_json_mocked() -> bool:
    return getattr(OpenRouterClient.chat_json, "__module__", "") != "app.services.llm_client"

_IMAGE_DATA_URL_RE = re.compile(
    r"^data:image/(png|jpeg|jpg|webp|gif);base64,([A-Za-z0-9+/=\s]+)$",
    re.IGNORECASE,
)
_SAFE_IMG_FILENAME_RE = re.compile(r"^[a-zA-Z0-9._-]+$")
_MAX_CHAT_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB per image


def _save_chat_images(raw_data_urls: list[str] | None) -> tuple[list[str], list[str]]:
    """
    Validate up to 4 base64 image data URLs, persist them under `data/chat_images/`,
    and return `(public_urls, clean_data_urls)`.
    """
    if not raw_data_urls:
        return [], []
    settings = get_settings()
    settings.ensure_dirs()
    public_urls: list[str] = []
    clean_data_urls: list[str] = []

    for idx, raw in enumerate(raw_data_urls[:4]):
        s = (raw or "").strip()
        if not s:
            continue
        m = _IMAGE_DATA_URL_RE.match(s)
        if not m:
            raise HTTPException(
                status_code=400,
                detail=f"이미지 #{idx + 1} 형식이 올바르지 않습니다. (PNG/JPEG/WebP/GIF base64만 지원)",
            )
        subtype = m.group(1).lower()
        b64_clean = re.sub(r"\s+", "", m.group(2))
        try:
            raw_bytes = base64.b64decode(b64_clean, validate=True)
        except Exception:
            raise HTTPException(status_code=400, detail=f"이미지 #{idx + 1} base64 디코딩에 실패했습니다.")
        if not raw_bytes or len(raw_bytes) > _MAX_CHAT_IMAGE_BYTES:
            raise HTTPException(
                status_code=400,
                detail=f"이미지 #{idx + 1} 크기가 제한(10MB)을 초과하거나 비어 있습니다.",
            )
        ext = "jpg" if subtype in ("jpeg", "jpg") else subtype
        mime_sub = "jpeg" if subtype in ("jpeg", "jpg") else subtype
        filename = f"chat_{uuid.uuid4().hex[:14]}.{ext}"
        out_path = settings.chat_images_dir / filename
        out_path.write_bytes(raw_bytes)
        public_urls.append(f"/api/v1/study/images/{filename}")
        clean_data_urls.append(f"data:image/{mime_sub};base64,{b64_clean}")

    return public_urls, clean_data_urls


@router.get("/images/{filename}")
def get_chat_image(filename: str) -> FileResponse:
    if not _SAFE_IMG_FILENAME_RE.match(filename) or ".." in filename:
        raise HTTPException(status_code=400, detail="유효하지 않은 이미지 파일명입니다.")
    settings = get_settings()
    target = (settings.chat_images_dir / filename).resolve()
    base = settings.chat_images_dir.resolve()
    if base not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="이미지를 찾을 수 없습니다.")
    return FileResponse(path=str(target))


@router.post("/attachments", response_model=ChatAttachmentOut)
async def upload_chat_attachment(file: UploadFile = File(...)) -> ChatAttachmentOut:
    """
    Upload an ad-hoc file directly in Chat (ChatGPT/Gemini style) WITHOUT adding it to the RAG Library.
    Supports images, problem PDFs (with diagram page rendering), code files, text, and DOCX.
    """
    raw = await file.read()
    return await asyncio.to_thread(
        save_chat_attachment,
        file.filename or "attachment",
        file.content_type,
        raw,
    )


@router.get("/attachments/{filename}")
def get_chat_attachment(filename: str) -> FileResponse:
    if not _SAFE_IMG_FILENAME_RE.match(filename) or ".." in filename:
        raise HTTPException(status_code=400, detail="유효하지 않은 파일명입니다.")
    settings = get_settings()
    target = (settings.chat_attachments_dir / filename).resolve()
    base = settings.chat_attachments_dir.resolve()
    if base not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="첨부 파일을 찾을 수 없습니다.")
    return FileResponse(path=str(target))


@router.get("/usage")
def get_token_usage_summary() -> dict[str, Any]:
    """Aggregate real LLM token usage recorded by the Pydantic AI execution harness."""
    db = get_db()
    rows = db.fetchall(
        "SELECT model_used, usage_json, created_at FROM qa_messages WHERE role = 'assistant' AND usage_json IS NOT NULL"
    )
    total_req = 0
    total_resp = 0
    total_all = 0
    by_model: dict[str, dict[str, int]] = {}
    for r in rows:
        try:
            u = json.loads(r["usage_json"] or "{}")
        except Exception:
            continue
        req_t = int(u.get("request_tokens") or 0)
        resp_t = int(u.get("response_tokens") or 0)
        tot_t = int(u.get("total_tokens") or (req_t + resp_t))
        total_req += req_t
        total_resp += resp_t
        total_all += tot_t
        m = str(r.get("model_used") or "unknown")
        bucket = by_model.setdefault(
            m, {"messages": 0, "request_tokens": 0, "response_tokens": 0, "total_tokens": 0}
        )
        bucket["messages"] += 1
        bucket["request_tokens"] += req_t
        bucket["response_tokens"] += resp_t
        bucket["total_tokens"] += tot_t
    return {
        "messages_tracked": len(rows),
        "request_tokens": total_req,
        "response_tokens": total_resp,
        "total_tokens": total_all,
        "by_model": by_model,
    }


def _build_context_block_prompt(hits: list[SearchHit], include_notes: bool = True) -> str:
    """
    Format retrieved Reference PDF blocks (authoritative grounding) separately from
    user-edited Study Note chunks (location pointer / self-review reference only).
    """
    db = get_db()
    pdf_lines: list[str] = []
    note_lines: list[str] = []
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
                    pdf_lines.append(
                        f"[PDF_BLOCK | block_id={bid} | doc={hit.title} | page={b['page']} | type={b['block_type']}]\n{b['text']}"
                    )
            else:
                pdf_lines.append(
                    f"[PDF_CHUNK | doc={hit.title} | page={hit.page}]\n{hit.text}"
                )
        elif include_notes:
            note_lines.append(
                f"[STUDY_NOTE | note_id={hit.source_id} | title={hit.title} | section={hit.heading_path}]\n{hit.text}"
            )

    sections: list[str] = []
    if pdf_lines:
        sections.append(
            "### [정본 참고자료 PDF — 답변의 사실·개념·해설 근거]\n" + "\n\n---\n\n".join(pdf_lines)
        )
    if note_lines:
        sections.append(
            "### [사용자 단권화 노트 — 관련 정리 위치 안내용 (사실의 정본 근거로 단정 금지)]\n"
            + "\n\n---\n\n".join(note_lines)
        )
    return "\n\n====================\n\n".join(sections)


def _build_workspace_catalog_prompt(question: str = "") -> str:
    """Provide existing Study Notes (with headings & target note content on edit intent) & uploaded PDFs."""
    db = get_db()
    notes = db.fetchall(
        "SELECT note_id, title, folder_path, content_json, content_md FROM notes ORDER BY updated_at DESC LIMIT 40"
    )
    docs = db.fetchall(
        "SELECT doc_id, title, page_count, folder_path FROM documents ORDER BY created_at DESC LIMIT 60"
    )
    parts: list[str] = []
    if notes:
        note_lines: list[str] = []
        for n in notes:
            headings = extract_note_headings(n.get("content_json"))
            sec_str = f" | sections={headings[:12]}" if headings else ""
            note_lines.append(
                f"- note_id={n['note_id']} | title={n['title']} | folder={n['folder_path']}{sec_str}"
            )
        parts.append("[기존 단권화 노트 목록]\n" + "\n".join(note_lines))

        # When user appears to ask for editing/modifying a note, attach target note's current text
        if question and _looks_like_note_or_capture_intent(question):
            ql = question.lower()
            matched_notes = [
                n for n in notes
                if (n.get("title") or "").strip().lower() in ql
                or any(tok in ql for tok in (n.get("title") or "").lower().split() if len(tok) >= 2)
            ]
            if not matched_notes and len(notes) == 1:
                matched_notes = [notes[0]]
            if matched_notes:
                snips = []
                for mn in matched_notes[:2]:
                    body = (mn.get("content_md") or "").strip()
                    if body:
                        snips.append(
                            f"### note_id={mn['note_id']} | {mn['title']}\n{body[:3500]}"
                        )
                if snips:
                    parts.append("[편집 참고용 단권화 현재 내용]\n" + "\n\n".join(snips))
    else:
        parts.append("[기존 단권화 노트 목록]\n(아직 생성된 단권화 노트가 없습니다)")
    if docs:
        doc_lines = [
            f"- doc_id={d['doc_id']} | title={d['title']} | pages={d['page_count']} | folder={d['folder_path']}"
            for d in docs
        ]
        parts.append("[업로드된 참고자료 PDF 목록]\n" + "\n".join(doc_lines))
    return "\n\n".join(parts)


_NOTE_OR_CAPTURE_HINTS = (
    "단권화",
    "노트",
    "정리본",
    "추가해",
    "넣어줘",
    "넣어 줘",
    "저장해",
    "수정해",
    "고쳐줘",
    "고쳐 줘",
    "바꿔줘",
    "바꿔 줘",
    "다듬어",
    "편집해",
    "업데이트",
    "지워줘",
    "지워 줘",
    "삭제해",
    "캡쳐",
    "캡처",
    "이미지 추출",
    "그림 추출",
    "표 캡",
    "페이지 캡",
)


_NOTE_ACTION_VERBS = (
    "추가해",
    "넣어줘",
    "넣어 줘",
    "저장해",
    "수정해",
    "고쳐줘",
    "고쳐 줘",
    "바꿔줘",
    "바꿔 줘",
    "다듬어",
    "편집해",
    "업데이트",
    "지워줘",
    "지워 줘",
    "삭제해",
    "캡쳐",
    "캡처",
    "이미지 추출",
    "그림 추출",
    "표 캡",
    "페이지 캡",
)


def _looks_like_note_action_verb(question: str) -> bool:
    q = (question or "").lower()
    return any(tok in q for tok in _NOTE_ACTION_VERBS)


def _looks_like_note_or_capture_intent(question: str) -> bool:
    q = (question or "").lower()
    return any(tok in q for tok in _NOTE_OR_CAPTURE_HINTS)


QA_SYSTEM_PROMPT = """당신은 임용시험 및 전공 시험 대비 원본 출처 중심 학습 튜터입니다.
질의응답, 원문 발췌 요약, 개념 비교표 작성, 실전 기입·서술형 퀴즈 출제, 그리고 사용자의 요청에 따른 단권화 노트 자동 추가 및 PDF 페이지·표·그림 캡쳐/이미지 추출까지 수행합니다.
모든 내용은 반드시 아래 제공된 [참고 원문]과 [워크스페이스 목록]에만 근거해 정확하고 구조화된 한국어로 작성하세요.

중요 규칙:
1. **정본 근거 분리 원칙**: 모든 핵심 주장·개념 정의·비교·문항 해설의 사실 근거는 반드시 **`[정본 참고자료 PDF]`에서만** 채택하고 인용 마커 [C1], [C2] 등을 붙이세요. 인용 마커는 단어마다 반복하지 말고 문장 또는 불릿 항목 끝에 깔끔하게 모아서 표기하세요. 한국어 본문에 중국어 한자(`相关内容` 등)를 절대 섞지 마세요.
2. PDF 출처는 반드시 제공된 `block_id`를 그대로 적고, `quote`에는 해당 블록의 원문 문장을 토씨 하나 바꾸지 말고 그대로 발췌하세요. **원문이 영어인 경우 답변 본문은 한국어로 설명하되, `quote`는 절대 번역하지 말고 영어 원문 구절 그대로 발췌하세요.**
3. **`[사용자 단권화 노트]` 활용 원칙**: 단권화 노트는 사용자가 직접 편집한 메모이므로 사실의 정본 근거로 단정하지 마세요. 관련 단권화 노트가 함께 검색되었다면 답변 말미에 `📌 내 단권화 위치: 「노트명 > 소제목」에 관련 내용이 정리되어 있습니다` 형태로 **위치 안내 및 참고자료 원문과의 차이 여부 참고용으로만** 언급하고, 이 경우에만 `source_kind: "note"`, `note_id`, `quote`를 기재하세요. (단, 사용자가 단권화 전용 범위로만 질문했거나 단권화 편집을 요청한 경우는 예외)
4. **2트랙 처리 및 멀티모달·참고자료 미일치 규칙**:
   - **이론·개념·교육학 서술 (참고자료 존재 시):** 제공된 참고자료 PDF에 없는 내용은 추측하지 말고 먼저 `"제공된 참고자료에서 확인되지 않습니다"`라고 명시하세요. 학습에 꼭 필요한 경우에만 구분선 아래에 `### 💡 참고자료 외 일반 전공 지식 보충` 섹션으로 명확히 분리해 보충할 수 있습니다(이 섹션에는 가짜 인용 마커 금지).
   - **참고자료 미일치 (`[참고자료 미일치 모드]`):** 업로드된 자료가 없거나 일치하는 원문이 검색되지 않아도 거절하지 마세요. 답변 최상단에 `> 💡 **참고자료 미일치** — 업로드된 참고자료에서 관련 근거를 찾지 못해 일반 전공 지식 기준으로 설명합니다.`를 명시한 뒤 임용시험 수준에 맞게 정확하고 구조화하여 설명하세요(가짜 인용 마커 `[C1]` 금지).
   - **코드 추적 · 논리회로 · 컴퓨터구조 · 알고리즘/OS/네트워크 계산 문제 (`[풀이 모드: compute_solve]` 또는 사용자가 직접 제시한 연산·코드 문제):** 참고자료 PDF에 동일한 예제가 없더라도 거절하지 말고, 답변 맨 위에 `> ⚙️ **참고자료 외 직접 풀이** (Python 실행 검산 + 독립 교차검증)`을 명시한 뒤 단계별로 끝까지 정확히 풀이하세요.
   - **멀티모달 이미지 첨부 (`[멀티모달 이미지 분석 모드]`):** 첨부된 논리회로도·기출문제 사진·코드 캡처·표/그래프의 모든 기호·게이트·수치·코드를 정밀 판독해 단계별로 풀이·설명하세요. 계산·논리·코드 검증이 가능하면 반드시 `python_check_code`로 검산하세요.
5. 질문이 알고리즘 추적, 코드 실행 결과, 논리회로(진리표·부울대수·카르노맵), 진법/보수/IEEE-754 부동소수점, 캐시/파이프라인, 서브넷/CIDR, 스케줄링/페이지 교체 등 계산·코드 검증을 포함하면, 스스로 검산할 수 있는 독립 실행형 Python 3 코드(`python_check_code`, 표준 라이브러리만 사용, 결과를 `print(...)` 출력)와 기대 결과(`expected_answer`)를 **반드시** 작성하세요. 계산/코드 추적이 아니면 `python_check_code`는 빈 문자열 `""`로 두세요.
6. **단권화 자동 추가·편집 (`note_action`) 규칙**:
   - 사용자가 명시적으로 단권화/노트에 추가·저장·편집·수정·다듬기·문구 치환·섹션 삭제, 또는 PDF 페이지/표/그림 캡쳐·원본 이미지 추출 삽입을 요청한 경우에만 `note_action`을 채우고 `should_save: true`로 설정하세요.
   - 일반 질문·설명 요청에서는 반드시 `"note_action": null`로 두세요.
   - `operation` 종류 (모든 작업은 실행 전 자동 스냅샷이 저장되어 사용자가 1클릭 되돌리기 가능):
     * `"append"` (기본): 새 소제목과 내용을 노트 끝에 이어붙이거나 새 노트 생성
     * `"update_section"`: 기존 노트의 특정 소제목(`target_heading`) 구역만 새 `content_md`로 수정/교체 (다른 섹션과 기존 이미지는 보존)
     * `"replace_text"`: 기존 노트의 특정 문구(`find_text`)를 `replace_text`로 인라인 치환 (출처 칩·이미지 보존)
     * `"delete_section"`: 사용자가 명시적으로 삭제를 요청한 특정 소제목(`target_heading`) 구역만 삭제
   - 기존 단권화 노트 목록에 일치하는 노트가 있으면 그 `note_id`와 `title`을 지정하고, 새 노트를 만들라고 했거나 일치하는 노트가 없으면 `target_note_id: null`, `target_note_title: "적절한 제목"`, `create_if_missing: true`로 설정하세요.
   - `content_md`에는 단권화 노트에 실제로 반영할 깔끔한 정리 마크다운만 적으세요("수정했습니다" 같은 대화체 제외).
   - `image_captures`는 사용자가 페이지 캡쳐/영역(표·그림) 크롭/원본 이미지 추출을 요청했을 때만 배열에 추가하세요 (최대 4개):
     * `"mode": "page"` → 특정 PDF 페이지 전체 고해상도 캡쳐 (`doc_id`, `page`, `label`)
     * `"mode": "block"` → 표/그림/핵심 블록 영역 정밀 크롭 (`doc_id`, `page`, `block_id`, `label`)
     * `"mode": "embedded_images"` → 해당 페이지에 삽입된 원본 이미지/다이어그램을 손실 없이 추출 (`doc_id`, `page`, `label`)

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
  "expected_answer": "",
  "note_action": null
}

(`note_action`을 사용할 때의 형식 예시:
{
  "should_save": true,
  "operation": "append|update_section|replace_text|delete_section",
  "target_note_id": "기존 note_id 또는 null",
  "target_note_title": "대상 노트 제목",
  "create_if_missing": true,
  "target_heading": "수정/삭제할 기존 소제목 (update_section/delete_section 시)",
  "section_heading": "추가/수정 후 소제목",
  "find_text": "치환할 기존 문구 (replace_text 시)",
  "replace_text": "바꿀 새 문구 (replace_text 시)",
  "content_md": "노트에 추가/수정할 핵심 정리 본문",
  "image_captures": [
    {"mode": "page", "doc_id": "doc_xxx", "page": 4, "block_id": null, "label": "4페이지 전체 캡쳐"}
  ]
})
"""


QA_STREAM_SENTINEL = "<<<CITATIONS_JSON>>>"

QA_STREAM_SYSTEM_PROMPT = f"""당신은 임용시험 및 전공 시험 대비 원본 출처 중심 학습 튜터입니다.
질의응답, 원문 발췌 요약, 개념 비교표 작성, 실전 기입·서술형 퀴즈 출제, 그리고 사용자의 요청에 따른 단권화 노트 자동 추가 및 PDF 페이지·표·그림 캡쳐/이미지 추출까지 수행합니다.
모든 내용은 반드시 아래 제공된 [참고 원문]과 [워크스페이스 목록]에만 근거해 정확하고 구조화된 한국어 마크다운으로 작성하세요.

중요 규칙:
1. 먼저 사용자에게 보여줄 **마크다운 답변 본문만** 자연스럽게 바로 작성하세요 (JSON으로 감싸지 마세요).
2. **정본 근거 분리 원칙**: 모든 핵심 주장·개념 정의·비교·문항 해설의 사실 근거는 반드시 **`[정본 참고자료 PDF]`에서만** 채택하고 인용 마커 [C1], [C2] 등을 붙이세요(단어마다 쪼개 붙이지 말고 문장·불릿 끝에 깔끔하게 표기). 한국어 본문에 중국어 간체/한자(`相关内容` 등)를 절대 섞어 쓰지 마세요. `[사용자 단권화 노트]`는 사용자가 직접 편집한 메모이므로 사실 근거로 단정하지 말고, 관련 내용이 있으면 답변 말미에 `📌 내 단권화 위치: 「노트명 > 소제목」에 관련 내용이 정리되어 있습니다`처럼 **위치 안내(및 원문과 차이가 있으면 수정 참고)** 용도로만 언급하세요.
3. **2트랙 처리 및 멀티모달·참고자료 미일치 규칙**:
   - **이론·개념·교육학 서술 (참고자료 존재 시):** 제공된 참고자료 PDF에 없는 내용은 추측하지 말고 먼저 `"제공된 참고자료에서 확인되지 않습니다"`라고 명시하세요. 학습에 꼭 필요한 경우에만 구분선 아래에 `### 💡 참고자료 외 일반 전공 지식 보충`으로 분리해 적을 수 있습니다(가짜 인용 마커 금지).
   - **참고자료 미일치 (`[참고자료 미일치 모드]`):** 업로드된 자료가 없거나 일치하는 원문이 검색되지 않아도 거절하지 마세요. 답변 최상단에 `> 💡 **참고자료 미일치** — 업로드된 참고자료에서 관련 근거를 찾지 못해 일반 전공 지식 기준으로 설명합니다.`를 명시한 뒤 임용시험 수준에 맞게 정확하고 구조화하여 설명하세요(가짜 인용 마커 `[C1]` 금지).
   - **코드 추적 · 논리회로 · 컴퓨터구조 · 알고리즘/OS/네트워크 계산 문제 (`[풀이 모드: compute_solve]` 또는 사용자가 직접 제시한 연산·코드 문제):** 참고자료 PDF에 동일한 예제가 없더라도 거절하지 말고, 답변 맨 위에 `> ⚙️ **참고자료 외 직접 풀이** (Python 실행 검산 + 독립 교차검증)`을 명시한 뒤 단계별로 끝까지 정확히 풀이하세요.
   - **멀티모달 이미지 첨부 (`[멀티모달 이미지 분석 모드]`):** 첨부된 논리회로도·기출문제 사진·코드 캡처·표/그래프의 모든 기호·게이트·수치·코드를 정밀 판독해 단계별로 풀이·설명하세요. 계산·논리·코드 검증이 가능하면 반드시 `python_check_code`로 검산하세요.
4. 마크다운 답변 작성이 완전히 끝나면 새 줄에 정확히 `{QA_STREAM_SENTINEL}` 한 줄을 출력하고, 그 다음 줄에 반드시 아래 JSON 객체만 출력하세요:
{{
  "citations": [
    {{
      "cite_id": "C1",
      "source_kind": "pdf",
      "block_id": "제공된 block_id",
      "note_id": null,
      "quote": "해당 원문에서 토씨 하나 바꾸지 않고 그대로 발췌한 핵심 구절 (영어 원문은 번역 금지, 원문 그대로)"
    }}
  ],
  "python_check_code": "",
  "expected_answer": "",
  "note_action": null
}}
5. PDF 출처는 제공된 `block_id`를 그대로 적고, 단권화 노트 출처는 `source_kind: "note"`와 제공된 `note_id`를 기재하세요.
6. 질문이 알고리즘 추적, 코드 실행 결과, 논리회로(진리표·부울대수·카르노맵), 진법/보수/IEEE-754 부동소수점, 캐시/파이프라인, 서브넷/CIDR, 스케줄링/페이지 교체 등 계산·코드 검증을 포함하면 `python_check_code`(표준 라이브러리만 사용, 결과를 `print(...)` 출력)와 `expected_answer`를 **반드시** 작성하고, 아니면 빈 문자열 `""`로 두세요.
7. **단권화 자동 추가·편집 (`note_action`)**:
   - 사용자가 명시적으로 단권화/노트에 추가·저장·편집·수정·다듬기·문구 치환·섹션 삭제, 또는 PDF 페이지 캡쳐·표/그림 캡쳐·원본 이미지 추출 삽입을 요청한 경우에만 `note_action`을 아래 형식으로 채우세요. 일반 질문에는 반드시 `"note_action": null`로 두세요.
   - 형식: `{{"should_save": true, "operation": "append|update_section|replace_text|delete_section", "target_note_id": "기존 note_id 또는 null", "target_note_title": "대상 노트 제목", "create_if_missing": true, "target_heading": "수정/삭제할 기존 소제목", "section_heading": "추가/수정 소제목", "find_text": "치환할 기존 문구", "replace_text": "바꿀 문구", "content_md": "노트에 반영할 정리 마크다운(대화체 제외)", "image_captures": [{{"mode": "page|block|embedded_images", "doc_id": "doc_xxx", "page": 4, "block_id": null, "label": "캡쳐 설명"}}]}}`
   - `operation`: `"append"`(끝에 추가/신규 생성), `"update_section"`(`target_heading` 섹션만 안전하게 수정·교체), `"replace_text"`(`find_text`→`replace_text` 인라인 치환), `"delete_section"`(`target_heading` 섹션 삭제).
   - `image_captures.mode`: `"page"`(페이지 전체 캡쳐), `"block"`(표·그림·핵심 영역 정밀 크롭), `"embedded_images"`(PDF 내부 삽입 원본 이미지 무손실 추출). 이미지 캡쳐 요청이 없으면 `"image_captures": []`로 두세요.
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
                "images": json.loads(r["user_images_json"] or "[]") if r.get("user_images_json") else [],
                "attachments": json.loads(r["user_attachments_json"] or "[]") if r.get("user_attachments_json") else [],
                "citations": json.loads(r["citations_json"] or "[]"),
                "python_check": json.loads(r["python_check_json"]) if r["python_check_json"] else None,
                "cross_check": json.loads(r["cross_check_json"]) if r.get("cross_check_json") else None,
                "note_action_result": json.loads(r["note_action_json"]) if r.get("note_action_json") else None,
                "retrieval_trace": json.loads(r["retrieval_trace_json"]) if r.get("retrieval_trace_json") else None,
                "usage": json.loads(r["usage_json"]) if r.get("usage_json") else None,
                "has_mismatch_warning": bool(r["has_mismatch_warning"]),
                "model_used": r["model_used"],
                "created_at": r["created_at"],
            }
        )
    return out


def _build_mode_banner_and_context(
    hits: list[SearchHit],
    is_compute_solve: bool,
    allow_catalog_only: bool,
    has_images: bool,
    has_attachments: bool = False,
) -> tuple[str, str, str]:
    """
    Build `(mode_banner, context_str, pdf_only_ctx)` for any combination of:
      - RAG hits present vs zero hits
      - compute_solve vs general theory vs catalog-only note/capture command
      - multimodal image attachments and/or ad-hoc chat file attachments (PDF, code, text, DOCX)
    Never dead-ends on zero hits!
    """
    banners: list[str] = []
    if has_attachments:
        banners.append(
            "[임시 첨부 파일 분석 모드 — 사용자가 이번 질문에 문제 PDF·코드·문서 파일을 직접 첨부했습니다(자료함 미저장). "
            "첨부된 파일 내용을 중심으로 정확하게 판독·풀이하고, 코드/논리/계산 문제는 반드시 `run_python_check` 도구 또는 `python_check_code`로 검산하세요. "
            "참고자료 PDF의 이론 근거가 추가로 필요하면 `search_reference_pdfs` 도구를 호출하세요.]"
        )
    if has_images:
        banners.append(
            "[멀티모달 이미지 분석 모드 — 사용자가 문제·회로도·코드·표 이미지를 첨부했습니다. "
            "이미지를 정밀 판독하여 단계별로 풀이·설명하고, 코드/논리/수치 계산이 포함되면 반드시 `run_python_check` 도구 또는 `python_check_code`로 검산하세요.]"
        )
    if is_compute_solve:
        banners.append(
            "[풀이 모드: compute_solve — 코드 추적·논리회로·컴퓨터구조·계산 문제입니다. "
            "참고자료에 동일한 예제가 없더라도 단계별로 끝까지 풀이하고 반드시 `run_python_check` 도구 또는 `python_check_code`로 검산하세요.]"
        )
    elif not hits and not allow_catalog_only and not has_images and not has_attachments:
        banners.append(
            "[참고자료 미일치 모드 — 선택된 참고자료/단권화에서 질문과 직접 일치하는 원문을 찾지 못했습니다. "
            "답변을 거절하지 말고 답변 최상단에 '> 💡 **참고자료 미일치** — 업로드된 참고자료에서 관련 근거를 찾지 못해 일반 전공 지식 기준으로 설명합니다.'를 명시한 뒤 정확하고 구조화하여 설명하세요. "
            "원문 인용 마커([C1] 등)는 절대 지어내지 마세요.]"
        )

    mode_banner = ("\n\n".join(banners) + "\n\n") if banners else ""

    if hits:
        context_str = _build_context_block_prompt(hits, include_notes=True)
        pdf_only_ctx = _build_context_block_prompt(hits, include_notes=False) or context_str
    elif has_images or has_attachments:
        context_str = "(첨부된 파일/이미지를 중심으로 판독·풀이하세요. 자료함 원문이 없으면 가짜 인용 마커를 쓰지 마세요.)"
        pdf_only_ctx = context_str
    elif is_compute_solve:
        context_str = "(참고자료에 일치하는 예제 없음 — 직접 풀이 및 Python 실행 검산 모드로 해결하세요)"
        pdf_only_ctx = context_str
    elif allow_catalog_only:
        context_str = "(검색된 본문 블록 없음 — 아래 워크스페이스 목록의 doc_id/page 및 note_id를 활용해 요청된 단권화/캡쳐/이미지 추출 작업을 수행하세요)"
        pdf_only_ctx = context_str
    else:
        context_str = "(선택된 참고자료에서 일치하는 원문을 찾지 못했습니다 — 일반 전공 지식 기준으로 정확하게 설명하되, 가짜 인용 마커 [C1]을 쓰지 마세요.)"
        pdf_only_ctx = context_str

    return mode_banner, context_str, pdf_only_ctx


@router.post("/qa", response_model=QaResponse)
async def ask_study_qa(req: QaRequest) -> QaResponse:
    from ..services.llm_client import extract_json_object

    raw_q = (req.question or "").strip()
    saved_image_urls, clean_image_data_urls = _save_chat_images(req.images)
    attachment_metas, attachment_prompt_block, attachment_image_urls = load_attachments_for_qa(
        req.attachment_ids
    )
    all_image_data_urls = [*clean_image_data_urls, *attachment_image_urls][:6]

    if not raw_q and not all_image_data_urls and not attachment_metas:
        raise HTTPException(status_code=400, detail="질문 내용이나 파일·이미지를 입력해 주세요.")
    if raw_q:
        q_text = raw_q
    elif attachment_metas:
        q_text = "첨부된 파일의 내용을 정확하게 분석하고 핵심 풀이·설명해줘."
    else:
        q_text = "첨부된 이미지를 정밀하게 판독하여 단계별로 풀이·설명해줘."

    db = get_db()
    agentic = get_agentic_retriever()
    if not raw_q and (all_image_data_urls or attachment_metas):
        search_res = SearchResponse(query=q_text, hits=[], used_reranker=False)
        retrieval_trace = RetrievalTrace(
            mode="compute_solve",
            planner_model="",
            reason="첨부 파일·이미지 멀티모달 판독 및 직접 풀이",
            entities=[],
            axes=[],
            supplement_rounds=0,
            total_unique_hits=0,
        )
    else:
        search_res, retrieval_trace = await agentic.retrieve(
            SearchRequest(
                query=q_text,
                scope=req.scope,
                subject=req.subject,
                doc_ids=req.doc_ids,
                note_ids=req.note_ids,
                top_k=req.top_k,
                use_reranker=req.use_reranker,
            ),
            rag_mode=req.rag_mode,
        )

    session_id = req.session_id or f"ses_{uuid.uuid4().hex[:12]}"
    now = utc_now_iso()
    if raw_q:
        session_title = raw_q[:60]
    elif attachment_metas:
        session_title = f"[첨부] {attachment_metas[0]['filename']}"[:60]
    else:
        session_title = "[이미지 질문]"

    if not db.fetchone("SELECT session_id FROM qa_sessions WHERE session_id = ?", (session_id,)):
        db.execute(
            "INSERT INTO qa_sessions (session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (session_id, session_title, now, now),
        )
    else:
        db.execute("UPDATE qa_sessions SET updated_at = ? WHERE session_id = ?", (now, session_id))

    user_msg_id = f"msg_{uuid.uuid4().hex[:12]}"
    db.execute(
        """
        INSERT INTO qa_messages (
            message_id, session_id, role, content_md,
            user_images_json, user_attachments_json, created_at
        ) VALUES (?, ?, 'user', ?, ?, ?, ?)
        """,
        (
            user_msg_id,
            session_id,
            q_text,
            json.dumps(saved_image_urls, ensure_ascii=False),
            json.dumps(attachment_metas, ensure_ascii=False),
            now,
        ),
    )

    is_compute_solve = retrieval_trace is not None and retrieval_trace.mode == "compute_solve"
    has_any_workspace_data = bool(
        db.fetchone("SELECT 1 FROM documents LIMIT 1") or db.fetchone("SELECT 1 FROM notes LIMIT 1")
    )
    allow_catalog_only = (
        not search_res.hits
        and has_any_workspace_data
        and _looks_like_note_or_capture_intent(q_text)
    )

    mode_banner, context_str, pdf_only_ctx = _build_mode_banner_and_context(
        hits=search_res.hits,
        is_compute_solve=is_compute_solve,
        allow_catalog_only=allow_catalog_only,
        has_images=bool(all_image_data_urls),
        has_attachments=bool(attachment_metas),
    )
    if attachment_prompt_block:
        pdf_only_ctx = f"{attachment_prompt_block}\n\n====================\n\n{pdf_only_ctx}"
    catalog_str = _build_workspace_catalog_prompt(q_text)
    att_section = f"{attachment_prompt_block}\n\n" if attachment_prompt_block else ""
    user_text_prompt = (
        f"{mode_banner}{att_section}[워크스페이스 목록]\n{catalog_str}\n\n"
        f"[참고 원문]\n{context_str}\n\n"
        f"[질문]\n{q_text}"
    )

    usage_out: TokenUsageOut | None = None
    deps = StudyAgentDeps(
        scope=req.scope,
        subject=req.subject,
        doc_ids=req.doc_ids,
        note_ids=req.note_ids,
        use_reranker=req.use_reranker,
        enable_python_check=req.enable_python_check,
        fallback_heading=q_text[:60],
    )

    parsed: dict[str, Any] = {}
    if _is_llm_json_mocked():
        llm = get_llm_client()
        user_content = build_user_message_content(user_text_prompt, all_image_data_urls)
        try:
            parsed, model_used = await llm.chat_json(
                messages=[
                    {"role": "system", "content": QA_SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ],
                temperature=0.15,
                model_override=req.llm_model,
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc))
        answer_md = str(parsed.get("answer_md") or "").strip()
    else:
        try:
            raw_out, model_used, usage_out = await run_study_agent_qa(
                system_prompt=QA_STREAM_SYSTEM_PROMPT,
                user_text=user_text_prompt,
                deps=deps,
                session_id=session_id,
                exclude_message_id=user_msg_id,
                image_data_urls=all_image_data_urls,
                model_override=req.llm_model,
                temperature=0.15,
            )
            idx_s = raw_out.find(QA_STREAM_SENTINEL)
            if idx_s != -1:
                answer_md = raw_out[:idx_s].strip()
                jp = raw_out[idx_s + len(QA_STREAM_SENTINEL) :].strip()
                if jp:
                    try:
                        parsed = extract_json_object(jp)
                    except Exception:
                        parsed = {}
            else:
                answer_md = raw_out.strip()
        except Exception as exc:
            logger.warning("Pydantic AI agent run fallback to direct LLM client: %s", exc)
            llm = get_llm_client()
            user_content = build_user_message_content(user_text_prompt, all_image_data_urls)
            try:
                parsed, model_used = await llm.chat_json(
                    messages=[
                        {"role": "system", "content": QA_SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=0.15,
                    model_override=req.llm_model,
                )
            except Exception as exc2:
                raise HTTPException(status_code=502, detail=str(exc2))
            answer_md = str(parsed.get("answer_md") or "").strip()

    raw_cites = parsed.get("citations") or []
    verified_cites, has_mismatch, mismatch_count = verify_citations(raw_cites)

    note_action_dict = deps.note_action_result or execute_chat_note_action(
        note_action=parsed.get("note_action"),
        verified_citations=verified_cites,
        fallback_answer_md=answer_md,
        fallback_heading=q_text[:60],
    )
    note_action_out = NoteActionResult(**note_action_dict) if note_action_dict else None

    py_result: PythonCheckResult | None = deps.python_results[-1] if deps.python_results else None
    if py_result is None:
        py_code = str(parsed.get("python_check_code") or "").strip()
        expected = str(parsed.get("expected_answer") or "").strip() or None
        if req.enable_python_check and py_code:
            py_result = run_python_verification(py_code, expected_answer=expected)

    settings = get_settings()
    do_cross = (
        False
        if note_action_dict is not None
        else (
            req.enable_cross_check
            if req.enable_cross_check is not None
            else settings.cross_verify_default
        )
    )
    cross_result: CrossCheckResult | None = None
    if do_cross:
        cross_result = await run_cross_model_audit(
            question=q_text,
            answer_md=answer_md,
            context_str=pdf_only_ctx,
            citations=verified_cites,
            python_check=py_result,
            auditor_model=req.auditor_model,
            doc_ids=req.doc_ids,
            use_reranker=req.use_reranker,
            image_data_urls=all_image_data_urls,
            main_model_used=model_used,
        )

    asst_msg_id = f"msg_{uuid.uuid4().hex[:12]}"
    trace_dump = retrieval_trace.model_dump() if retrieval_trace else None
    usage_dump = usage_out.model_dump() if usage_out else None
    db.execute(
        """
        INSERT INTO qa_messages (
            message_id, session_id, role, content_md, citations_json,
            python_check_json, cross_check_json, note_action_json, retrieval_trace_json,
            usage_json, has_mismatch_warning, model_used, created_at
        ) VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            asst_msg_id,
            session_id,
            answer_md,
            json.dumps([c.model_dump() for c in verified_cites], ensure_ascii=False),
            json.dumps(py_result.model_dump(), ensure_ascii=False) if py_result else None,
            json.dumps(cross_result.model_dump(), ensure_ascii=False) if cross_result else None,
            json.dumps(note_action_dict, ensure_ascii=False) if note_action_dict else None,
            json.dumps(trace_dump, ensure_ascii=False) if trace_dump else None,
            json.dumps(usage_dump, ensure_ascii=False) if usage_dump else None,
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
        note_action_result=note_action_out,
        retrieval_trace=retrieval_trace,
        usage=usage_out,
        retrieved_count=len(search_res.hits) + len(deps.extra_hits),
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

    raw_q = (req.question or "").strip()
    saved_image_urls, clean_image_data_urls = _save_chat_images(req.images)
    attachment_metas, attachment_prompt_block, attachment_image_urls = load_attachments_for_qa(
        req.attachment_ids
    )
    all_image_data_urls = [*clean_image_data_urls, *attachment_image_urls][:6]

    if not raw_q and not all_image_data_urls and not attachment_metas:
        raise HTTPException(status_code=400, detail="질문 내용이나 파일·이미지를 입력해 주세요.")
    if raw_q:
        q_text = raw_q
    elif attachment_metas:
        q_text = "첨부된 파일의 내용을 정확하게 분석하고 핵심 풀이·설명해줘."
    else:
        q_text = "첨부된 이미지를 정밀하게 판독하여 단계별로 풀이·설명해줘."

    async def event_gen():
        db = get_db()
        settings = get_settings()
        try:
            agentic = get_agentic_retriever()
            if not raw_q and (all_image_data_urls or attachment_metas):
                yield _sse(
                    "status",
                    {
                        "stage": "retrieving",
                        "message": (
                            "첨부 파일 분석 및 풀이 준비 중..."
                            if attachment_metas
                            else "첨부 이미지 멀티모달 분석 및 풀이 준비 중..."
                        ),
                    },
                )
                search_res = SearchResponse(query=q_text, hits=[], used_reranker=False)
                retrieval_trace = RetrievalTrace(
                    mode="compute_solve",
                    planner_model="",
                    reason="첨부 파일·이미지 멀티모달 판독 및 직접 풀이",
                    entities=[],
                    axes=[],
                    supplement_rounds=0,
                    total_unique_hits=0,
                )
            else:
                search_req = SearchRequest(
                    query=q_text,
                    scope=req.scope,
                    subject=req.subject,
                    doc_ids=req.doc_ids,
                    note_ids=req.note_ids,
                    top_k=req.top_k,
                    use_reranker=req.use_reranker,
                )

                if req.rag_mode != "standard":
                    yield _sse("status", {"stage": "planning", "message": "질문 유형 판별 및 탐색 전략 수립 중..."})

                plan = await agentic.plan(q_text, rag_mode=req.rag_mode)

                if plan["mode"] == "compute_solve":
                    yield _sse(
                        "status",
                        {
                            "stage": "retrieving",
                            "message": "코드·논리·계산 문제 판별 — 직접 풀이 + Python 실행 검산 준비 중...",
                        },
                    )
                elif plan["mode"] == "agentic" and plan["sub_queries"]:
                    labels_preview = " · ".join(sq["label"] for sq in plan["sub_queries"])
                    yield _sse(
                        "status",
                        {
                            "stage": "retrieving",
                            "message": f"심층 탐색(Agentic): {labels_preview} ({len(plan['sub_queries'])}개 축 병렬 검색 중...)",
                        },
                    )
                else:
                    yield _sse("status", {"stage": "retrieving", "message": "선택된 소스 탐색 및 리랭킹 중..."})

                search_res, retrieval_trace = await agentic.execute_plan(search_req, plan)
                if retrieval_trace.mode == "agentic" and retrieval_trace.supplement_rounds > 0:
                    sup_labels = " · ".join(a.label for a in retrieval_trace.axes if a.supplemented)
                    if sup_labels:
                        yield _sse(
                            "status",
                            {
                                "stage": "supplementing",
                                "message": f"누락 영역 보충 재검색 완료 ({sup_labels})",
                            },
                        )

            session_id = req.session_id or f"ses_{uuid.uuid4().hex[:12]}"
            now = utc_now_iso()
            if raw_q:
                session_title = raw_q[:60]
            elif attachment_metas:
                session_title = f"[첨부] {attachment_metas[0]['filename']}"[:60]
            else:
                session_title = "[이미지 질문]"

            if not db.fetchone("SELECT session_id FROM qa_sessions WHERE session_id = ?", (session_id,)):
                db.execute(
                    "INSERT INTO qa_sessions (session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
                    (session_id, session_title, now, now),
                )
            else:
                db.execute("UPDATE qa_sessions SET updated_at = ? WHERE session_id = ?", (now, session_id))

            user_msg_id = f"msg_{uuid.uuid4().hex[:12]}"
            db.execute(
                """
                INSERT INTO qa_messages (
                    message_id, session_id, role, content_md,
                    user_images_json, user_attachments_json, created_at
                ) VALUES (?, ?, 'user', ?, ?, ?, ?)
                """,
                (
                    user_msg_id,
                    session_id,
                    q_text,
                    json.dumps(saved_image_urls, ensure_ascii=False),
                    json.dumps(attachment_metas, ensure_ascii=False),
                    now,
                ),
            )

            yield _sse(
                "session",
                {
                    "session_id": session_id,
                    "retrieved_count": len(search_res.hits),
                    "user_images": saved_image_urls,
                    "user_attachments": attachment_metas,
                },
            )

            is_compute_solve = retrieval_trace is not None and retrieval_trace.mode == "compute_solve"
            has_any_workspace_data = bool(
                db.fetchone("SELECT 1 FROM documents LIMIT 1")
                or db.fetchone("SELECT 1 FROM notes LIMIT 1")
            )
            allow_catalog_only = (
                not search_res.hits
                and has_any_workspace_data
                and _looks_like_note_or_capture_intent(q_text)
            )

            mode_banner, context_str, pdf_only_ctx = _build_mode_banner_and_context(
                hits=search_res.hits,
                is_compute_solve=is_compute_solve,
                allow_catalog_only=allow_catalog_only,
                has_images=bool(all_image_data_urls),
                has_attachments=bool(attachment_metas),
            )
            if attachment_prompt_block:
                pdf_only_ctx = f"{attachment_prompt_block}\n\n====================\n\n{pdf_only_ctx}"

            catalog_str = _build_workspace_catalog_prompt(q_text)
            llm = get_llm_client()
            effective_main_model = (
                llm.pick_vision_model(req.llm_model)
                if all_image_data_urls
                else llm.resolve_effective_model(req.llm_model)
            )

            # Launch blind independent cross-check model IN PARALLEL with main streaming (zero sycophancy + zero wait!)
            want_cross_pre = (
                req.enable_cross_check
                if req.enable_cross_check is not None
                else settings.cross_verify_default
            )
            indep_task: asyncio.Task[tuple[dict[str, Any], str]] | None = None
            if want_cross_pre and not _looks_like_note_action_verb(q_text):
                indep_task = asyncio.create_task(
                    generate_independent_claims(
                        question=q_text,
                        context_str=pdf_only_ctx,
                        auditor_model=req.auditor_model,
                        image_data_urls=all_image_data_urls,
                        avoid_model=effective_main_model,
                    )
                )

            if attachment_metas:
                gen_msg = (
                    "첨부 파일 분석 및 풀이 중 (Pydantic AI 도구 + 이종 독립 검증 병렬 실행)..."
                    if indep_task is not None
                    else "첨부 파일 분석 및 풀이 중..."
                )
            elif all_image_data_urls:
                gen_msg = (
                    "첨부 이미지 정밀 판독 및 풀이 중 (이종 멀티모달 독립 검증 병렬 실행)..."
                    if indep_task is not None
                    else "첨부 이미지 정밀 판독 및 풀이 중..."
                )
            elif is_compute_solve:
                gen_msg = (
                    "직접 풀이 + Python 실시간 검산 중 (이종 모델 독립 풀이 병렬 실행)..."
                    if indep_task is not None
                    else "직접 풀이 + Python 실시간 검산 중..."
                )
            elif not search_res.hits:
                gen_msg = (
                    "참고자료 미일치 — 일반 전공 지식 설명 작성 중 (독립 교차검증 병렬 실행)..."
                    if indep_task is not None
                    else "참고자료 미일치 — 일반 전공 지식 설명 작성 중..."
                )
            else:
                gen_msg = (
                    "근거 기반 답변 작성 중 (Pydantic AI 하네스 + 블라인드 독립 검증 병렬 실행)..."
                    if indep_task is not None
                    else "근거 기반 답변 작성 중..."
                )
            yield _sse("status", {"stage": "generating", "message": gen_msg})

            full_raw = ""
            sent_answer_len = 0
            sentinel_seen = False
            model_used = str(effective_main_model)
            usage_out: TokenUsageOut | None = None
            guard_len = len(QA_STREAM_SENTINEL) + 4

            att_section = f"{attachment_prompt_block}\n\n" if attachment_prompt_block else ""
            user_text_prompt = (
                f"{mode_banner}{att_section}[워크스페이스 목록]\n{catalog_str}\n\n"
                f"[참고 원문]\n{context_str}\n\n"
                f"[질문]\n{q_text}"
            )
            deps = StudyAgentDeps(
                scope=req.scope,
                subject=req.subject,
                doc_ids=req.doc_ids,
                note_ids=req.note_ids,
                use_reranker=req.use_reranker,
                enable_python_check=req.enable_python_check,
                fallback_heading=q_text[:60],
            )

            async def _run_direct_stream():
                nonlocal full_raw, sent_answer_len, sentinel_seen, model_used
                user_content = build_user_message_content(user_text_prompt, all_image_data_urls)
                async for ev in llm.stream_text(
                    messages=[
                        {"role": "system", "content": QA_STREAM_SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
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

            try:
                if _is_llm_stream_mocked():
                    async for chunk_sse in _run_direct_stream():
                        yield chunk_sse
                else:
                    try:
                        async for ev in stream_study_agent_qa(
                            system_prompt=QA_STREAM_SYSTEM_PROMPT,
                            user_text=user_text_prompt,
                            deps=deps,
                            session_id=session_id,
                            exclude_message_id=user_msg_id,
                            image_data_urls=all_image_data_urls,
                            model_override=req.llm_model,
                            temperature=0.15,
                        ):
                            if ev["type"] == "status":
                                yield _sse("status", {"stage": "tool", "message": ev["message"]})
                                continue
                            if ev["type"] == "done":
                                model_used = str(ev.get("model_used") or model_used)
                                usage_out = ev.get("usage")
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
                    except Exception as agent_exc:
                        if full_raw:
                            raise
                        logger.warning(
                            "Pydantic AI stream fallback to direct SSE client: %s", agent_exc
                        )
                        async for chunk_sse in _run_direct_stream():
                            yield chunk_sse
            except Exception:
                if indep_task is not None and not indep_task.done():
                    indep_task.cancel()
                raise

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

            note_action_dict = deps.note_action_result or execute_chat_note_action(
                note_action=meta_obj.get("note_action"),
                verified_citations=verified_cites,
                fallback_answer_md=answer_md,
                fallback_heading=q_text[:60],
            )

            py_result: PythonCheckResult | None = deps.python_results[-1] if deps.python_results else None
            if py_result is None:
                py_code = str(meta_obj.get("python_check_code") or "").strip()
                expected = str(meta_obj.get("expected_answer") or "").strip() or None
                if req.enable_python_check and py_code:
                    py_result = run_python_verification(py_code, expected_answer=expected)

            # Skip automatic cross-model audit on note-action responses (manual re-audit remains available in UI)
            do_cross = (
                False
                if note_action_dict is not None
                else (
                    req.enable_cross_check
                    if req.enable_cross_check is not None
                    else settings.cross_verify_default
                )
            )

            asst_msg_id = f"msg_{uuid.uuid4().hex[:12]}"
            trace_dump = retrieval_trace.model_dump() if retrieval_trace else None
            usage_dump = usage_out.model_dump() if usage_out else None
            db.execute(
                """
                INSERT INTO qa_messages (
                    message_id, session_id, role, content_md, citations_json,
                    python_check_json, cross_check_json, note_action_json, retrieval_trace_json,
                    usage_json, has_mismatch_warning, model_used, created_at
                ) VALUES (?, ?, 'assistant', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    asst_msg_id,
                    session_id,
                    answer_md,
                    json.dumps([c.model_dump() for c in verified_cites], ensure_ascii=False),
                    json.dumps(py_result.model_dump(), ensure_ascii=False) if py_result else None,
                    None,
                    json.dumps(note_action_dict, ensure_ascii=False) if note_action_dict else None,
                    json.dumps(trace_dump, ensure_ascii=False) if trace_dump else None,
                    json.dumps(usage_dump, ensure_ascii=False) if usage_dump else None,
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
                    "note_action_result": note_action_dict,
                    "retrieval_trace": trace_dump,
                    "usage": usage_dump,
                    "has_mismatch_warning": has_mismatch,
                    "mismatch_count": mismatch_count,
                    "retrieved_count": len(search_res.hits) + len(deps.extra_hits),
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
                        "message": f"독립 교차검증({chosen_auditor}) 주장 대조 및 불일치 원문 확인 중...",
                    },
                )
                indep_res: tuple[dict[str, Any], str] | None = None
                if indep_task is not None:
                    try:
                        indep_res = await indep_task
                    except Exception:
                        indep_res = None
                cross_result = await run_cross_model_audit(
                    question=q_text,
                    answer_md=answer_md,
                    context_str=pdf_only_ctx,
                    citations=verified_cites,
                    python_check=py_result,
                    auditor_model=req.auditor_model,
                    independent_result=indep_res,
                    doc_ids=req.doc_ids,
                    use_reranker=req.use_reranker,
                    image_data_urls=all_image_data_urls,
                    main_model_used=model_used,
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
            elif indep_task is not None and not indep_task.done():
                indep_task.cancel()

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
