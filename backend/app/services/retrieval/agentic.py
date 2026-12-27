from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from ...config import get_settings
from ...models import (
    RetrievalAxisTrace,
    RetrievalTrace,
    SearchHit,
    SearchRequest,
    SearchResponse,
)
from ..llm_client import get_llm_client
from .hybrid import HybridRetriever, get_retriever

logger = logging.getLogger(__name__)

StatusCallback = Callable[[str, str], Awaitable[None]]

PLANNER_SYSTEM_PROMPT = """당신은 임용시험(정보·컴퓨터 전공 및 교육학) RAG 검색 전략 플래너입니다.
사용자의 질문을 분석하여 아래 3가지 모드 중 가장 적합한 1가지를 선택하세요.

판별 기준 (`mode`):
1. `"compute_solve"` (전공 코드·논리·계산 직접 풀이):
   - 사용자가 직접 제시한 코드(C/Python/Java/의사코드) 실행 결과·시간복잡도·변수 추적 문제
   - 논리회로(부울대수 간소화·카르노맵·진리표·조합/순차회로·플립플롭), 컴퓨터구조(진법·2의 보수·IEEE-754 부동소수점·캐시 매핑·파이프라인 해저드·가상메모리 주소 변환) 계산 문제
   - 운영체제(CPU 스케줄링·은행원 알고리즘·페이지 교체), 네트워크(CIDR/서브넷·체크섬·슬라이딩 윈도우), DB/알고리즘 수치 추적 문제
   - 참고자료 PDF에 동일한 예제가 없더라도 모델 풀이 + 로컬 Python 실행 검산 + 독립 교차검증으로 해결해야 하는 문제
2. `"standard"` (기본 하이브리드 검색):
   - 단일 개념·정의·원리 1개를 참고자료에서 찾는 질문 (예: "SRTF 단점이 뭐야?", "선행조직자 정의 알려줘")
   - 특정 PDF 페이지 캡쳐, 이미지 추출, 단권화 추가/수정/삭제 같은 작업 명령
3. `"agentic"` (다중 축 심층 탐색):
   - 2개 이상의 이론·개념·알고리즘·학자를 비교·대조·구분하는 질문 (예: "브루너, 오수벨, 가네 비교", "SRTF vs RR vs MLFQ")
   - 개념 정리 + 기출문제/출제경향 등 서로 다른 성격의 근거를 동시에 요구하는 복합 질문

`sub_queries` 설계 규칙 (`mode == "agentic"`일 때만 2~5개 작성, 그 외에는 빈 배열 `[]`):
- 각 핵심 대상(엔티티/이론/알고리즘)과 기출/사례 축을 분리해 누락을 방지하세요.
- `label`: UI에 표시할 2~10자 짧은 이름 (예: "브루너 핵심", "오수벨 핵심", "가네 핵심", "기출 출제")
- `query`: 한국어 핵심 전공 용어 중심 검색어 (조사는 줄이고 핵심 키워드 위주)
- `alt_query`: 1차 검색 결과가 부족할 때 보충 재검색할 확장 키워드 (영문 원어·동의어·상위 개념 포함)

반드시 아래 JSON 스키마만 출력하세요:
{
  "mode": "standard | agentic | compute_solve",
  "reason": "1문장 한국어 판단 근거",
  "entities": ["추출된 핵심 개념/학자/주제"],
  "sub_queries": [
    {
      "label": "축 이름",
      "query": "1차 핵심 검색어",
      "alt_query": "누락 시 보충 확장 검색어"
    }
  ]
}
"""


def _is_weak_axis_result(hits: list[SearchHit], used_reranker: bool) -> bool:
    if not hits:
        return True
    top = hits[0]
    if used_reranker and top.rerank_score is not None:
        return top.rerank_score < 0.28 and top.bm25_score <= 0.0
    return top.dense_score < 0.30 and top.bm25_score <= 0.0


def _merge_hits_with_fair_quota(
    axis_hit_lists: list[list[SearchHit]],
    target_total: int,
) -> list[SearchHit]:
    """
    Round-robin quota merge across all axes so no entity/topic is starved out
    by another entity that happens to have more chunks.
    """
    seen: set[str] = set()
    merged: list[SearchHit] = []
    if not axis_hit_lists:
        return merged

    max_depth = max((len(lst) for lst in axis_hit_lists), default=0)
    for depth in range(max_depth):
        for lst in axis_hit_lists:
            if depth >= len(lst):
                continue
            hit = lst[depth]
            if hit.chunk_id in seen:
                continue
            seen.add(hit.chunk_id)
            merged.append(hit)
            if len(merged) >= target_total:
                return merged
    return merged


class AgenticRetriever:
    """
    Bounded 2-Step Agentic RAG Router & Multi-Query Orchestrator (separated from HybridRetriever):
      1) LLM Planner (DeepSeek V4.1 Flash, reasoning_effort='low') classifies standard vs agentic
         and decomposes multi-entity/compound questions into 2..5 orthogonal sub-queries + alt_queries.
      2) Parallel HybridRetriever execution across all sub-queries.
      3) Coverage check: any axis with 0 or weak hits gets at most 1 supplement retry using alt_query.
      4) Fair round-robin quota merge guaranteeing every entity/axis gets representation in final context.
    """

    def __init__(self, base_retriever: HybridRetriever | None = None) -> None:
        self.base_retriever = base_retriever or get_retriever()

    async def plan(
        self,
        question: str,
        rag_mode: Literal["auto", "standard", "agentic"] = "auto",
    ) -> dict[str, Any]:
        settings = get_settings()
        planner_model = settings.agentic_planner_model.strip() or settings.openrouter_model

        if rag_mode == "standard":
            return {
                "mode": "standard",
                "planner_model": "",
                "reason": "기본 하이브리드 검색 모드",
                "entities": [],
                "sub_queries": [],
            }

        force_hint = (
            "\n\n[강제 지시] 사용자가 심층 탐색(agentic)을 직접 요청했습니다. 반드시 mode를 \"agentic\"으로 설정하고 2~5개의 sub_queries를 설계하세요."
            if rag_mode == "agentic"
            else ""
        )

        llm = get_llm_client()
        try:
            parsed, used_model = await llm.chat_json(
                messages=[
                    {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                    {"role": "user", "content": f"[사용자 질문]\n{question}{force_hint}"},
                ],
                temperature=0.05,
                max_tokens=2048,
                model_override=planner_model,
                reasoning_effort="low",
            )
        except Exception as exc:
            logger.warning("Agentic planner fallback to standard: %s", exc)
            return {
                "mode": "standard",
                "planner_model": planner_model,
                "reason": "플래너 호출 폴백으로 기본 하이브리드 검색 실행",
                "entities": [],
                "sub_queries": [],
            }

        mode = str(parsed.get("mode") or "standard").strip().lower()
        if rag_mode == "agentic":
            mode = "agentic"
        elif mode not in ("standard", "agentic", "compute_solve"):
            mode = "standard"

        raw_subs = parsed.get("sub_queries") or []
        clean_subs: list[dict[str, str]] = []
        max_subs = max(2, min(6, settings.agentic_max_sub_queries))
        for idx, item in enumerate(raw_subs[:max_subs], start=1):
            if isinstance(item, dict):
                q = str(item.get("query") or "").strip()
                if not q:
                    continue
                lbl = str(item.get("label") or f"축 {idx}").strip()[:24]
                alt = str(item.get("alt_query") or "").strip()
                clean_subs.append({"label": lbl, "query": q, "alt_query": alt})
            elif isinstance(item, str) and item.strip():
                clean_subs.append({"label": f"축 {idx}", "query": item.strip(), "alt_query": ""})

        if mode == "agentic" and len(clean_subs) < 2:
            if rag_mode == "agentic":
                clean_subs = [{"label": "핵심 탐색", "query": question.strip(), "alt_query": ""}]
            else:
                mode = "standard"

        entities = [
            str(e).strip()
            for e in (parsed.get("entities") or [])
            if str(e).strip()
        ][:8]

        return {
            "mode": mode,
            "planner_model": used_model,
            "reason": str(parsed.get("reason") or "").strip(),
            "entities": entities,
            "sub_queries": clean_subs,
        }

    async def execute_plan(
        self,
        req: SearchRequest,
        plan: dict[str, Any],
        on_status: StatusCallback | None = None,
    ) -> tuple[SearchResponse, RetrievalTrace]:
        settings = get_settings()

        # Compute / CS problem-solving mode: optionally pull up to 4 related PDF formula chunks, never fail on 0 hits
        if plan["mode"] == "compute_solve":
            if on_status:
                await on_status("retrieving", "코드·논리·계산 문제 판별 — 관련 공식 참고 탐색 및 직접 풀이 준비 중...")
            opt_req = SearchRequest(
                query=req.query,
                scope="pdf" if req.scope == "all" else req.scope,
                subject=req.subject,
                doc_ids=req.doc_ids,
                note_ids=req.note_ids,
                top_k=min(4, req.top_k),
                use_reranker=req.use_reranker,
            )
            res = await asyncio.to_thread(self.base_retriever.search, opt_req)
            trace = RetrievalTrace(
                mode="compute_solve",
                planner_model=plan.get("planner_model", ""),
                reason=plan.get("reason", "코드·논리회로·계산 문제로 직접 풀이 및 Python 검산 모드로 전환"),
                entities=plan.get("entities", []),
                axes=[],
                supplement_rounds=0,
                total_unique_hits=len(res.hits),
            )
            return res, trace

        # Standard single-pass Hybrid RAG
        if plan["mode"] != "agentic" or not plan["sub_queries"]:
            if on_status:
                await on_status("retrieving", "선택된 소스 하이브리드 탐색 및 리랭킹 중...")
            res = await asyncio.to_thread(self.base_retriever.search, req)
            trace = RetrievalTrace(
                mode="standard",
                planner_model=plan.get("planner_model", ""),
                reason=plan.get("reason", ""),
                entities=plan.get("entities", []),
                axes=[],
                supplement_rounds=0,
                total_unique_hits=len(res.hits),
            )
            return res, trace

        # Agentic Multi-Query Parallel Hybrid RAG
        sub_queries: list[dict[str, str]] = plan["sub_queries"]
        labels_preview = " · ".join(sq["label"] for sq in sub_queries)
        if on_status:
            await on_status(
                "retrieving",
                f"심층 탐색(Agentic): {labels_preview} ({len(sub_queries)}개 축 병렬 검색 중...)",
            )

        per_axis_k = max(
            3,
            min(
                6,
                (max(req.top_k, settings.agentic_top_k) + len(sub_queries) - 1)
                // len(sub_queries)
                + 1,
            ),
        )

        def _run_one(q_text: str) -> SearchResponse:
            sub_req = SearchRequest(
                query=q_text,
                scope=req.scope,
                subject=req.subject,
                doc_ids=req.doc_ids,
                note_ids=req.note_ids,
                top_k=per_axis_k,
                use_reranker=req.use_reranker,
            )
            return self.base_retriever.search(sub_req)

        # Round 1: Parallel hybrid retrieval across all planned axes
        round1_results: list[SearchResponse] = await asyncio.gather(
            *(asyncio.to_thread(_run_one, sq["query"]) for sq in sub_queries)
        )

        # Round 2 (Bounded max 1 supplement pass): Retry under-covered axes with alt_query
        supplement_targets: list[tuple[int, str]] = []
        for idx, (sq, res) in enumerate(zip(sub_queries, round1_results)):
            if _is_weak_axis_result(res.hits, res.used_reranker):
                alt_q = sq.get("alt_query") or ""
                if alt_q and alt_q.lower() != sq["query"].lower():
                    supplement_targets.append((idx, alt_q))

        supplement_rounds = 0
        supplemented_map: dict[int, str] = {}
        final_axis_hits: list[list[SearchHit]] = [list(r.hits) for r in round1_results]

        if supplement_targets:
            supplement_rounds = 1
            sup_labels = " · ".join(sub_queries[i]["label"] for i, _ in supplement_targets[:3])
            if on_status:
                await on_status(
                    "supplementing",
                    f"누락 근거 보충 재검색 중 ({sup_labels})...",
                )
            sup_results: list[SearchResponse] = await asyncio.gather(
                *(asyncio.to_thread(_run_one, alt_q) for _, alt_q in supplement_targets[:3])
            )
            for (idx, alt_q), sup_res in zip(supplement_targets[:3], sup_results):
                supplemented_map[idx] = alt_q
                if sup_res.hits:
                    existing_ids = {h.chunk_id for h in final_axis_hits[idx]}
                    extra = [h for h in sup_res.hits if h.chunk_id not in existing_ids]
                    if not final_axis_hits[idx]:
                        final_axis_hits[idx] = extra
                    else:
                        final_axis_hits[idx] = (extra + final_axis_hits[idx])[:per_axis_k]

        # Fair round-robin quota merge guaranteeing every axis gets context slots
        target_total = max(req.top_k, settings.agentic_top_k)
        merged_hits = _merge_hits_with_fair_quota(final_axis_hits, target_total=target_total)

        if not merged_hits:
            fallback_res = await asyncio.to_thread(self.base_retriever.search, req)
            merged_hits = fallback_res.hits

        axes_trace = [
            RetrievalAxisTrace(
                label=sq["label"],
                query=sq["query"],
                hit_count=len(final_axis_hits[idx]),
                supplemented=idx in supplemented_map,
                supplement_query=supplemented_map.get(idx),
            )
            for idx, sq in enumerate(sub_queries)
        ]

        trace = RetrievalTrace(
            mode="agentic",
            planner_model=plan.get("planner_model", ""),
            reason=plan.get("reason", ""),
            entities=plan.get("entities", []),
            axes=axes_trace,
            supplement_rounds=supplement_rounds,
            total_unique_hits=len(merged_hits),
        )
        used_reranker = any(r.used_reranker for r in round1_results)
        return (
            SearchResponse(
                query=req.query,
                hits=merged_hits,
                used_reranker=used_reranker,
            ),
            trace,
        )

    async def retrieve(
        self,
        req: SearchRequest,
        rag_mode: Literal["auto", "standard", "agentic"] = "auto",
        on_status: StatusCallback | None = None,
    ) -> tuple[SearchResponse, RetrievalTrace]:
        if rag_mode != "standard" and on_status:
            await on_status("planning", "질문 유형 판별 및 탐색 전략 수립 중...")
        plan = await self.plan(req.query, rag_mode=rag_mode)
        return await self.execute_plan(req, plan, on_status=on_status)


_AGENTIC_RETRIEVER: AgenticRetriever | None = None


def get_agentic_retriever() -> AgenticRetriever:
    global _AGENTIC_RETRIEVER
    if _AGENTIC_RETRIEVER is None:
        _AGENTIC_RETRIEVER = AgenticRetriever()
    return _AGENTIC_RETRIEVER
