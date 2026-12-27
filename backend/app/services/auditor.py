from __future__ import annotations

import asyncio
import logging
from typing import Any

from ..config import get_settings
from ..db import get_db
from ..models import (
    CitationRef,
    ClaimComparisonItem,
    CrossCheckIssue,
    CrossCheckResult,
    PythonCheckResult,
    SearchRequest,
)
from .llm_client import build_user_message_content, get_llm_client, is_text_only_model
from .retrieval.hybrid import get_retriever

logger = logging.getLogger(__name__)


INDEPENDENT_CLAIMS_PROMPT = """당신은 임용시험(정보·컴퓨터 전공 및 교육학) 수험생을 위한 독립 검증 모델입니다.
다른 AI의 답변을 보지 않고, 오직 아래 [정본 참고자료 PDF], [질문], 그리고 첨부된 이미지(있을 경우)만을 바탕으로 질문의 핵심 검증 항목(주장)을 3~7개 항목으로 독립 추출하여 정리하세요.

규칙:
1. 각 항목(`topic`)은 시험 채점·개념 구분·계산 단계의 핵심 포인트(예: "발견학습의 특징", "선행조직자 학자", "최종 출력값", "카르노맵 간소화 식", "캐시 히트율" 등)로 짧고 명확하게 적으세요.
2. **참고자료가 있는 이론·개념 질문**은 제공된 참고자료 근거에 기반한 간결한 핵심 결론(5~25자)을 적으세요.
3. **참고자료가 없는 일반 이론 질문**이거나 **코드 실행 추적 · 논리회로 · 컴퓨터구조 · 알고리즘/OS/네트워크 계산 문제**, 또는 **첨부 이미지(회로도·기출사진·코드 캡처·그래프)** 문제는 이미지와 전공 지식을 바탕으로 직접 정밀 판독·계산하여 각 단계 결과와 핵심 정답을 `stance`에 독립 기재하세요.
4. 불확실한 추측은 피하고 근거가 명확한 사실만 기재하세요.

반드시 아래 JSON 스키마만 출력하세요:
{
  "independent_summary": "1~2문장 독립 핵심 요약",
  "claims": [
    {
      "topic": "검증 항목명",
      "stance": "이 모델의 간결한 결론 또는 계산 결과",
      "evidence_quote": "참고자료 원문 핵심 구절 (직접 계산 문제이거나 없으면 빈 문자열)"
    }
  ]
}
"""


CLAIM_DIFF_AUDIT_PROMPT = """당신은 임용시험 오개념 탐지 전문 '주장 단위 독립 교차검증 심판(Claim-Level Cross-Check Comparator)'입니다.
두 모델이 **서로의 답변을 보지 않고 독립적으로 생성한 결과**([1차 메인 모델 답변] vs [2차 검증 모델의 독립 핵심 주장])를 [정본 참고자료 PDF] 및 [Python 검산 결과]와 대조하여 주장 단위 비교표와 최종 감수 판정을 작성하세요.

중요 판정 규칙:
1. 각 핵심 검증 항목(`topic`)별로:
   - `main_stance`: 1차 메인 모델이 제시한 핵심 입장 (5~25자 간결 요약, 누락 시 `"누락"`)
   - `auditor_stance`: 2차 독립 모델이 제시한 핵심 입장 (5~25자 간결 요약, 누락 시 `"누락"`)
   - `status`:
     * `"match"` (일치): 두 모델의 핵심 의미가 같고 참고자료/Python 검산과도 부합
     * `"verify_source"` (원문 확인): 두 모델의 주장이 서로 충돌하거나, 한 모델이 원문/Python 검산과 어긋나는 오개념·용어 오류를 포함함
     * `"supplement"` (보완 필요): 충돌은 없으나 한쪽 모델만 중요한 조건·예외·개념을 언급하고 다른 쪽이 누락함
   - `search_query`: `status == "verify_source"`일 때 정본 참고자료 PDF에서 진위를 재검색하기 위한 핵심 키워드 (일치 시 빈 문자열 `""`)
2. 전체 판정 (`verdict`):
   - `"conflict"`: `"verify_source"` 항목이 1건 이상이거나 치명적 오개념/계산 오류 존재
   - `"warn"`: `"verify_source"`는 없으나 `"supplement"`(보완 필요) 또는 경미한 주의 사항이 존재
   - `"pass"`: 모든 핵심 주장이 일치하고 원문·계산과 정확히 부합

반드시 아래 JSON 스키마만 출력하세요:
{
  "verdict": "pass | warn | conflict",
  "summary": "1~2문장 한국어 감수 총평",
  "claims": [
    {
      "topic": "검증 항목",
      "main_stance": "메인 모델 입장 (또는 누락)",
      "auditor_stance": "감수 모델 입장 (또는 누락)",
      "status": "match | verify_source | supplement",
      "note": "불일치/보완 시 1줄 이유 (일치 시 빈 문자열)",
      "search_query": "원문 확인 필요 시 재검색 키워드"
    }
  ],
  "issues": [
    {
      "severity": "high | medium | low",
      "category": "misconception | unsupported_claim | omission | calculation | terminology",
      "detail": "문제가 되는 구체적 서술과 이유",
      "suggestion": "정확한 수정 방향"
    }
  ],
  "corrected_points": [
    "수험생이 오개념 없이 기억해야 할 정확한 핵심 보정 문장 (오류가 없으면 빈 배열)"
  ]
}
"""


async def generate_independent_claims(
    question: str,
    context_str: str,
    auditor_model: str | None = None,
    image_data_urls: list[str] | None = None,
    avoid_model: str | None = None,
) -> tuple[dict[str, Any], str]:
    """
    Blind independent claim generation: runs in parallel with the main model
    WITHOUT ever seeing the main model's response (eliminating sycophancy bias).
    Supports multimodal image inputs and automatically picks a cross-family vision model
    if images are attached while a text-only auditor model is selected.
    """
    settings = get_settings()
    target_model = (auditor_model or settings.openrouter_auditor_model).strip()
    if not target_model:
        raise RuntimeError("교차 검증 모델이 설정되지 않았습니다.")

    llm = get_llm_client()
    if image_data_urls and is_text_only_model(target_model):
        target_model = llm.pick_vision_model(target_model, avoid_model=avoid_model)

    user_prompt = f"[질문]\n{question}\n\n[정본 참고자료 PDF]\n{context_str}"
    user_content = build_user_message_content(user_prompt, image_data_urls)
    return await llm.chat_json(
        messages=[
            {"role": "system", "content": INDEPENDENT_CLAIMS_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=0.05,
        model_override=target_model,
        reasoning_effort="low",
    )


def _search_pdf_evidence_for_claim(
    query: str,
    doc_ids: list[str] | None = None,
    use_reranker: bool = True,
) -> list[CitationRef]:
    """Targeted PDF-only re-retrieval to settle a disagreement (`verify_source`) claim."""
    clean_q = (query or "").strip()
    if not clean_q:
        return []

    retriever = get_retriever()
    res = retriever.search(
        SearchRequest(
            query=clean_q,
            scope="pdf",
            doc_ids=doc_ids if doc_ids else None,
            top_k=2,
            use_reranker=use_reranker,
        )
    )
    if not res.hits:
        return []

    db = get_db()
    refs: list[CitationRef] = []
    for idx, hit in enumerate(res.hits[:2], start=1):
        block_id = hit.block_ids[0] if hit.block_ids else None
        bbox = hit.bbox
        quote = hit.text.strip()[:220]
        if block_id:
            brow = db.fetchone(
                "SELECT text, bbox_x1, bbox_y1, bbox_x2, bbox_y2 FROM blocks WHERE block_id = ?",
                (block_id,),
            )
            if brow:
                quote = str(brow.get("text") or quote).strip()[:220]
                if brow.get("bbox_x1") is not None:
                    bbox = [
                        float(brow["bbox_x1"]),
                        float(brow["bbox_y1"]),
                        float(brow["bbox_x2"]),
                        float(brow["bbox_y2"]),
                    ]
        refs.append(
            CitationRef(
                cite_id=f"V{idx}",
                source_kind="pdf",
                doc_id=hit.source_id,
                doc_name=hit.title,
                page=hit.page or 1,
                block_id=block_id,
                bbox=bbox,
                quote=quote,
                verification_status="verified",
                match_score=100.0,
                matched_block_id=block_id,
                verification_note="불일치 항목 원문 재검색 근거",
            )
        )
    return refs


def _parse_audit_payload(
    parsed: dict[str, Any],
    model_used: str,
    independent_mode: bool,
    doc_ids: list[str] | None = None,
    use_reranker: bool = True,
) -> CrossCheckResult:
    verdict_raw = str(parsed.get("verdict") or "warn").strip().lower()
    if verdict_raw not in ("pass", "warn", "conflict"):
        verdict_raw = "warn"

    claims_out: list[ClaimComparisonItem] = []
    re_retrieved_count = 0
    verify_budget = 3

    for raw_cl in (parsed.get("claims") or [])[:10]:
        if not isinstance(raw_cl, dict):
            continue
        topic = str(raw_cl.get("topic") or "").strip()
        if not topic:
            continue
        status_raw = str(raw_cl.get("status") or "match").strip().lower()
        if status_raw not in ("match", "verify_source", "supplement"):
            status_raw = "verify_source" if "verify" in status_raw or "conflict" in status_raw else "match"

        evidence_cites: list[CitationRef] = []
        if status_raw == "verify_source" and verify_budget > 0:
            verify_budget -= 1
            sq = str(raw_cl.get("search_query") or f"{topic} {raw_cl.get('main_stance', '')}").strip()
            try:
                evidence_cites = _search_pdf_evidence_for_claim(
                    sq,
                    doc_ids=doc_ids,
                    use_reranker=use_reranker,
                )
                if evidence_cites:
                    re_retrieved_count += len(evidence_cites)
            except Exception as exc:
                logger.warning("Disagreement PDF re-retrieval failed for '%s': %s", topic, exc)

        claims_out.append(
            ClaimComparisonItem(
                topic=topic,
                main_stance=str(raw_cl.get("main_stance") or "-").strip(),
                auditor_stance=str(raw_cl.get("auditor_stance") or "-").strip(),
                status=status_raw,  # type: ignore[arg-type]
                note=str(raw_cl.get("note") or "").strip(),
                evidence_citations=evidence_cites,
            )
        )

    # Ensure verdict stays consistent with claim-level findings
    if any(c.status == "verify_source" for c in claims_out):
        verdict_raw = "conflict"
    elif verdict_raw == "pass" and any(c.status == "supplement" for c in claims_out):
        verdict_raw = "warn"

    issues: list[CrossCheckIssue] = []
    for raw_i in parsed.get("issues") or []:
        if not isinstance(raw_i, dict):
            continue
        sev = str(raw_i.get("severity") or "medium").lower()
        if sev not in ("high", "medium", "low"):
            sev = "medium"
        cat = str(raw_i.get("category") or "misconception").lower()
        if cat not in ("misconception", "unsupported_claim", "omission", "calculation", "terminology"):
            cat = "misconception"
        detail = str(raw_i.get("detail") or "").strip()
        if detail:
            issues.append(
                CrossCheckIssue(
                    severity=sev,  # type: ignore[arg-type]
                    category=cat,  # type: ignore[arg-type]
                    detail=detail,
                    suggestion=str(raw_i.get("suggestion") or "").strip(),
                )
            )

    corrected = [str(p).strip() for p in (parsed.get("corrected_points") or []) if str(p).strip()]
    summary = str(parsed.get("summary") or "").strip() or (
        "핵심 주장이 원문 및 독립 검증 결과와 일치합니다."
        if verdict_raw == "pass"
        else "두 모델 간 불일치 또는 보완 필요 항목이 발견되었습니다."
    )

    return CrossCheckResult(
        executed=True,
        auditor_model=model_used,
        verdict=verdict_raw,  # type: ignore[arg-type]
        summary=summary,
        independent_mode=independent_mode,
        claims=claims_out,
        re_retrieved_count=re_retrieved_count,
        issues=issues,
        corrected_points=corrected,
    )


async def run_cross_model_audit(
    question: str,
    answer_md: str,
    context_str: str,
    citations: list[CitationRef],
    python_check: PythonCheckResult | None = None,
    auditor_model: str | None = None,
    independent_result: tuple[dict[str, Any], str] | None = None,
    doc_ids: list[str] | None = None,
    use_reranker: bool = True,
    image_data_urls: list[str] | None = None,
    main_model_used: str | None = None,
) -> CrossCheckResult:
    """
    True Blind Independent Claim-Level Cross-Model Audit:
      1) Uses pre-computed parallel `independent_result` (or runs `generate_independent_claims`
         blind to the main model's answer to avoid sycophancy bias).
      2) Decomposes & compares Main vs Independent Auditor claims into a structured table
         (`match` / `verify_source` / `supplement`).
      3) For any `verify_source` conflict claims, automatically runs targeted PDF-only
         re-retrieval and attaches clickable verified PDF `CitationRef`s.
    """
    settings = get_settings()
    target_model = (auditor_model or settings.openrouter_auditor_model).strip()
    if not target_model:
        return CrossCheckResult(
            executed=False,
            auditor_model="",
            verdict="error",
            summary="교차 검증 모델이 설정되지 않았습니다.",
            error_message="OPENROUTER_AUDITOR_MODEL is empty",
        )

    # Step 1: Blind Independent Claims (either pre-generated in parallel or generated now)
    indep_parsed: dict[str, Any]
    indep_model_used: str
    if independent_result is not None:
        indep_parsed, indep_model_used = independent_result
    else:
        try:
            indep_parsed, indep_model_used = await generate_independent_claims(
                question=question,
                context_str=context_str,
                auditor_model=target_model,
                image_data_urls=image_data_urls,
                avoid_model=main_model_used,
            )
        except Exception as exc:
            return CrossCheckResult(
                executed=False,
                auditor_model=target_model,
                verdict="error",
                summary="독립 교차 검증 모델 호출 중 오류가 발생했습니다.",
                error_message=str(exc),
            )

    # Backwards-compatible fast path when a legacy mock directly returned a final verdict object
    if "verdict" in indep_parsed and "claims" not in indep_parsed:
        return _parse_audit_payload(
            indep_parsed,
            model_used=indep_model_used,
            independent_mode=False,
            doc_ids=doc_ids,
            use_reranker=use_reranker,
        )

    # Format blind independent claims cleanly
    indep_claims_lines: list[str] = []
    if indep_parsed.get("independent_summary"):
        indep_claims_lines.append(f"독립 요약: {indep_parsed['independent_summary']}")
    for cl in indep_parsed.get("claims") or []:
        if isinstance(cl, dict) and cl.get("topic"):
            ev = f" (근거: {cl['evidence_quote']})" if cl.get("evidence_quote") else ""
            indep_claims_lines.append(f"- {cl['topic']}: {cl.get('stance', '')}{ev}")
    indep_text = "\n".join(indep_claims_lines) if indep_claims_lines else "(독립 주장 추출 없음)"

    cite_lines = []
    for c in citations:
        src = (
            f"{c.doc_name} p.{c.page}"
            if c.source_kind == "pdf"
            else f"단권화:{c.note_title}"
        )
        cite_lines.append(
            f"- [{c.cite_id}] ({src}, 원문대조={c.verification_status} {c.match_score:.0f}%): \"{c.quote}\""
        )
    cites_text = "\n".join(cite_lines) if cite_lines else "(인용 없음)"

    py_text = "(Python 검산 미실행)"
    if python_check and python_check.executed:
        py_text = (
            f"exit_code={python_check.exit_code}, "
            f"matches_expected={python_check.matches_expected}\n"
            f"code:\n{python_check.code}\n"
            f"stdout: {python_check.stdout}\n"
            f"stderr: {python_check.stderr}"
        )

    compare_prompt = (
        f"[질문]\n{question}\n\n"
        f"[1차 메인 모델 답변]\n{answer_md}\n\n"
        f"[2차 독립 모델({indep_model_used})의 블라인드 독립 핵심 주장]\n{indep_text}\n\n"
        f"[로컬 인용 대조 결과]\n{cites_text}\n\n"
        f"[로컬 Python 실행 검산 결과]\n{py_text}\n\n"
        f"[정본 참고자료 PDF]\n{context_str}"
    )

    # Step 2: Claim-by-claim comparison & conflict detection
    comparator_model = settings.agentic_planner_model.strip() or target_model
    llm = get_llm_client()
    try:
        diff_parsed, _ = await llm.chat_json(
            messages=[
                {"role": "system", "content": CLAIM_DIFF_AUDIT_PROMPT},
                {"role": "user", "content": compare_prompt},
            ],
            temperature=0.05,
            max_tokens=8192,
            model_override=comparator_model,
            reasoning_effort="low",
        )
    except Exception as exc:
        return CrossCheckResult(
            executed=False,
            auditor_model=indep_model_used,
            verdict="error",
            summary="주장 단위 교차 비교 중 오류가 발생했습니다.",
            error_message=str(exc),
        )

    # Step 3: Parse claim comparison + automatic PDF-only re-retrieval on `verify_source` conflicts
    return await asyncio.to_thread(
        _parse_audit_payload,
        diff_parsed,
        indep_model_used,
        True,
        doc_ids,
        use_reranker,
    )
