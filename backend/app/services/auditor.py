from __future__ import annotations

from ..config import get_settings
from ..models import (
    CitationRef,
    CrossCheckIssue,
    CrossCheckResult,
    PythonCheckResult,
)
from .llm_client import get_llm_client


AUDITOR_SYSTEM_PROMPT = """당신은 정보·컴퓨터 전공 및 교육학 임용시험 수험생을 위한 엄격한 '독립 교차 검증 감수위원(Independent Fact & Misconception Auditor)'입니다.
1차 AI 모델(DeepSeek)이 작성한 답변을 [원본 참고 자료] 및 [Python 실행 검산 결과]와 대조하여 오개념·왜곡·근거 없는 과잉 주장·계산 오류만 냉정하게 적발하세요.

검수 기준 (임용 99%+ 정확도 목표):
1. misconception (오개념 — 치명적): 개념 정의가 뒤바뀌었거나(예: 준거참조 vs 규준참조, 선점 vs 비선점, 최악 vs 평균 시간복잡도, 1NF~BCNF 조건, 동기화 조건 등) 전공/교육학 이론과 어긋난 설명.
2. unsupported_claim (원문 이탈): 제공된 [원본 참고 자료]에 근거가 없는데 단정적으로 서술한 내용.
3. calculation (계산/코드 추적 오류): Python 샌드박스 실행 결과나 수학/진법/서브넷/스케줄링 계산과 모순되는 설명.
4. terminology (용어 오류): 임용 채점 기준에서 감점될 수 있는 부정확한 핵심 용어 사용.
5. omission (중요 누락): 질문에 답하기 위해 원문에 명시된 핵심 조건/예외를 빠뜨린 경우.

판정 규칙 (`verdict`):
- "pass": 오개념·원문 왜곡·계산 오류가 전혀 없고 핵심 근거가 정확함.
- "warn": 치명적 오개념은 없으나 원문 외 보충 설명, 모호한 표현, 경미한 누락이 있음.
- "conflict": 오개념, 원문과 모순되는 주장, 또는 Python 검산과 불일치하는 계산/코드 추적 오류가 1건 이상 존재함.

반드시 아래 JSON 스키마만 출력하세요:
{
  "verdict": "pass | warn | conflict",
  "summary": "1~2문장 한국어 감수 총평",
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


async def run_cross_model_audit(
    question: str,
    answer_md: str,
    context_str: str,
    citations: list[CitationRef],
    python_check: PythonCheckResult | None = None,
    auditor_model: str | None = None,
) -> CrossCheckResult:
    """
    Run an independent cross-family LLM (default: z-ai/glm-5.3-flash, switchable to
    google/gemini-3.7-flash, qwen/qwen3.8-flash, upstage/solar-pro-4-contributor)
    via the same OpenRouter key to catch misconceptions and unsupported claims.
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

    user_prompt = (
        f"[질문]\n{question}\n\n"
        f"[1차 모델 답변]\n{answer_md}\n\n"
        f"[로컬 인용 대조 결과]\n{cites_text}\n\n"
        f"[로컬 Python 실행 검산 결과]\n{py_text}\n\n"
        f"[원본 참고 자료]\n{context_str}"
    )

    llm = get_llm_client()
    try:
        parsed, model_used = await llm.chat_json(
            messages=[
                {"role": "system", "content": AUDITOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.05,
            max_tokens=4096,
            model_override=target_model,
            reasoning_effort="low",
        )
    except Exception as exc:
        return CrossCheckResult(
            executed=False,
            auditor_model=target_model,
            verdict="error",
            summary="교차 검증 모델 호출 중 오류가 발생했습니다.",
            error_message=str(exc),
        )

    raw_verdict = str(parsed.get("verdict") or "warn").lower().strip()
    if raw_verdict not in ("pass", "warn", "conflict"):
        raw_verdict = "warn"

    issues: list[CrossCheckIssue] = []
    for item in parsed.get("issues") or []:
        if not isinstance(item, dict):
            continue
        sev = str(item.get("severity") or "medium").lower().strip()
        if sev not in ("high", "medium", "low"):
            sev = "medium"
        cat = str(item.get("category") or "misconception").lower().strip()
        if cat not in (
            "misconception",
            "unsupported_claim",
            "omission",
            "calculation",
            "terminology",
        ):
            cat = "misconception"
        detail = str(item.get("detail") or "").strip()
        if not detail:
            continue
        issues.append(
            CrossCheckIssue(
                severity=sev,  # type: ignore[arg-type]
                category=cat,  # type: ignore[arg-type]
                detail=detail,
                suggestion=str(item.get("suggestion") or "").strip(),
            )
        )

    # Escalate verdict to conflict if any high-severity issue was found
    if any(i.severity == "high" for i in issues) and raw_verdict == "pass":
        raw_verdict = "conflict"

    corrected = [str(x).strip() for x in (parsed.get("corrected_points") or []) if str(x).strip()]

    return CrossCheckResult(
        executed=True,
        auditor_model=model_used or target_model,
        verdict=raw_verdict,  # type: ignore[arg-type]
        summary=str(parsed.get("summary") or "").strip(),
        issues=issues,
        corrected_points=corrected,
    )
