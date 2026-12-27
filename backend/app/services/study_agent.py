from __future__ import annotations

import asyncio
import base64
import logging
import re
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from openai import AsyncOpenAI
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    BinaryContent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.usage import UsageLimits

from ..config import get_settings
from ..db import get_db
from ..models import (
    PythonCheckResult,
    SearchHit,
    SearchRequest,
    SearchScopeType,
    SubjectType,
    TokenUsageOut,
)
from .http_utils import get_ssl_verify
from .llm_client import OpenRouterClient
from .note_actions import execute_chat_note_action
from .python_sandbox import run_python_verification
from .retrieval.hybrid import get_retriever

logger = logging.getLogger(__name__)

_DATA_URL_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", re.DOTALL)


@dataclass
class StudyAgentDeps:
    """Typed dependency container for the Pydantic AI lightweight study harness."""

    scope: SearchScopeType = "all"
    subject: SubjectType | None = None
    doc_ids: list[str] | None = None
    note_ids: list[str] | None = None
    use_reranker: bool = True
    enable_python_check: bool = True
    fallback_heading: str = ""
    on_tool_status: Callable[[str], None] | None = None

    # Mutable runtime accumulators populated by tool calls
    python_results: list[PythonCheckResult] = field(default_factory=list)
    note_action_result: dict[str, Any] | None = None
    extra_hits: list[SearchHit] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)


def build_pydantic_chat_model(
    model_override: str | None = None,
    has_images: bool = False,
    temperature: float = 0.15,
) -> tuple[OpenAIChatModel, OpenAIChatModelSettings, str, str]:
    """
    Build a Pydantic AI `OpenAIChatModel` honoring our exact 3-way provider routing:
      1) `gemini/*` -> Google AI Studio Official OpenAI-compatible API (`GEMINI_API_KEY`)
      2) `deepseek/*` -> OpenGateway Direct API (`OPENGATEWAY_API_KEY`, e.g. DeepSeek V4.1 Flash Eco)
      3) Everything else -> OpenRouter (`OPENROUTER_API_KEY`, `provider.sort='price'`)
    """
    orc = OpenRouterClient()
    chosen_req = orc.pick_vision_model(model_override) if has_images else model_override
    endpoint_base, headers, is_gemini, resolved_model = orc._resolve_endpoint(chosen_req)
    is_opengateway = orc.is_opengateway_direct_model(resolved_model)

    auth_val = headers.get("Authorization", "")
    api_key = auth_val[7:].strip() if auth_val.lower().startswith("bearer ") else auth_val
    extra_headers = {
        k: v
        for k, v in headers.items()
        if k.lower() not in ("authorization", "content-type")
    }

    wire_model = orc.strip_gemini_prefix(resolved_model) if is_gemini else resolved_model
    http_client = httpx.AsyncClient(
        verify=get_ssl_verify(),
        timeout=httpx.Timeout(orc.timeout, connect=20.0),
    )
    openai_client = AsyncOpenAI(
        base_url=endpoint_base,
        api_key=api_key,
        default_headers=extra_headers or None,
        http_client=http_client,
    )
    provider = OpenAIProvider(openai_client=openai_client)

    settings_kwargs: dict[str, Any] = {"temperature": temperature}
    provider_kind = "gemini" if is_gemini else ("opengateway" if is_opengateway else "openrouter")
    if provider_kind == "openrouter" and "openrouter.ai" in endpoint_base:
        settings_kwargs["max_tokens"] = 32768
        settings_kwargs["extra_body"] = {
            "provider": {
                "sort": orc.provider_sort,
                "allow_fallbacks": orc.allow_fallbacks,
            }
        }

    model_settings = OpenAIChatModelSettings(**settings_kwargs)
    chat_model = OpenAIChatModel(wire_model, provider=provider)
    display_model = (
        f"gemini/{orc.strip_gemini_prefix(resolved_model)}"
        if is_gemini
        else resolved_model
    )
    return chat_model, model_settings, display_model, provider_kind


def load_session_history(
    session_id: str,
    exclude_message_id: str | None = None,
    max_recent_messages: int = 10,
) -> list[ModelMessage]:
    """
    Pi-inspired multi-turn conversation memory with automatic compaction:
      - Loads prior messages from `qa_messages` for `session_id`
      - Compacts older turns (beyond the last `max_recent_messages`) into a concise bullet summary
      - Truncates individual verbose assistant responses cleanly to keep input tokens lean
    """
    if not session_id:
        return []
    db = get_db()
    rows = db.fetchall(
        """
        SELECT message_id, role, content_md
        FROM qa_messages
        WHERE session_id = ?
        ORDER BY created_at ASC
        """,
        (session_id,),
    )
    if exclude_message_id:
        rows = [r for r in rows if r["message_id"] != exclude_message_id]
    if not rows:
        return []

    history: list[ModelMessage] = []
    older = rows[:-max_recent_messages] if len(rows) > max_recent_messages else []
    recent = rows[-max_recent_messages:]

    if older:
        summary_lines: list[str] = ["[이전 대화 요약 (자동 압축)]"]
        for r in older[-10:]:
            prefix = "사용자" if r["role"] == "user" else "튜터"
            snippet = " ".join((r["content_md"] or "").split())[:140]
            if snippet:
                summary_lines.append(f"- {prefix}: {snippet}")
        history.append(ModelRequest(parts=[UserPromptPart(content="\n".join(summary_lines))]))
        history.append(
            ModelResponse(
                parts=[TextPart(content="이전 대화 맥락을 확인했습니다. 이어서 정확하게 답변하겠습니다.")]
            )
        )

    for r in recent:
        txt = (r["content_md"] or "").strip()
        if not txt:
            continue
        if r["role"] == "user":
            history.append(ModelRequest(parts=[UserPromptPart(content=txt[:2000])]))
        elif r["role"] == "assistant":
            compact_asst = txt[:1800] + ("\n...(이하 생략)" if len(txt) > 1800 else "")
            history.append(ModelResponse(parts=[TextPart(content=compact_asst)]))

    # Ensure history ends with a ModelResponse if non-empty (clean alternation before new ModelRequest)
    while history and isinstance(history[-1], ModelRequest):
        history.pop()
    return history


def build_pydantic_user_prompt(
    text: str,
    image_data_urls: list[str] | None = None,
) -> str | list[Any]:
    """Convert text + optional base64 data URLs into Pydantic AI multimodal `UserContent` parts."""
    clean_imgs = [u for u in (image_data_urls or []) if u]
    if not clean_imgs:
        return text

    parts: list[Any] = [text]
    for data_url in clean_imgs:
        m = _DATA_URL_RE.match(data_url.strip())
        if not m:
            continue
        media_type = m.group(1).lower()
        try:
            raw_bytes = base64.b64decode(m.group(2))
        except Exception:
            continue
        parts.append(BinaryContent(data=raw_bytes, media_type=media_type))
    return parts if len(parts) > 1 else text


def _format_pdf_hits_for_tool(hits: list[SearchHit]) -> str:
    if not hits:
        return "(일치하는 정본 참고자료 PDF 블록을 찾지 못했습니다.)"
    db = get_db()
    lines: list[str] = []
    seen: set[str] = set()
    for hit in hits:
        if hit.source_kind != "pdf":
            continue
        if hit.block_ids:
            ph = ",".join("?" * len(hit.block_ids))
            brows = db.fetchall(
                f"SELECT block_id, page, block_type, text FROM blocks WHERE block_id IN ({ph}) ORDER BY page ASC, block_index ASC",
                tuple(hit.block_ids),
            )
            for b in brows:
                bid = b["block_id"]
                if bid in seen:
                    continue
                seen.add(bid)
                lines.append(
                    f"[PDF_BLOCK | block_id={bid} | doc={hit.title} | page={b['page']} | type={b['block_type']}]\n{b['text']}"
                )
        else:
            lines.append(f"[PDF_CHUNK | doc={hit.title} | page={hit.page}]\n{hit.text}")
    return "\n\n---\n\n".join(lines) if lines else "(일치하는 참고자료 없음)"


def create_study_agent(system_prompt: str) -> Agent[StudyAgentDeps, str]:
    """
    Create a lightweight, `pi`-inspired Pydantic AI Agent with 4 crisp composable tools:
      1. `search_reference_pdfs`: On-demand authoritative textbook/exam PDF retrieval
      2. `search_study_notes`: Check user's Study Notes for location pointers
      3. `run_python_check`: Execute Python 3 code in sandbox & inspect real stdout/stderr before answering!
      4. `manage_study_note`: Safely append/edit/replace/delete Study Notes & capture PDF pages/regions with Undo
    """
    agent: Agent[StudyAgentDeps, str] = Agent(
        deps_type=StudyAgentDeps,
        instructions=system_prompt,
        retries=1,
    )

    @agent.tool
    async def search_reference_pdfs(
        ctx: RunContext[StudyAgentDeps],
        query: str,
        top_k: int = 5,
    ) -> str:
        """추가 근거가 필요하거나 누락된 개념·용어·기출 해설을 정본 참고자료 PDF에서 직접 재검색합니다."""
        clean_q = (query or "").strip()
        if not clean_q:
            return "(검색어가 비어 있습니다.)"
        ctx.deps.tool_calls.append(f"search_pdfs:{clean_q[:24]}")
        if ctx.deps.on_tool_status:
            ctx.deps.on_tool_status(f"도구 실행: 참고자료 추가 검색 ({clean_q[:28]})...")
        retriever = get_retriever()
        res = await asyncio.to_thread(
            retriever.search,
            SearchRequest(
                query=clean_q,
                scope="pdf",
                subject=ctx.deps.subject,
                doc_ids=ctx.deps.doc_ids,
                top_k=max(1, min(10, int(top_k))),
                use_reranker=ctx.deps.use_reranker,
            ),
        )
        ctx.deps.extra_hits.extend(res.hits)
        return _format_pdf_hits_for_tool(res.hits)

    @agent.tool
    async def search_study_notes(
        ctx: RunContext[StudyAgentDeps],
        query: str,
        top_k: int = 3,
    ) -> str:
        """사용자의 단권화 노트에서 관련 내용이 정리된 위치(노트명·소제목)를 확인합니다."""
        clean_q = (query or "").strip()
        if not clean_q:
            return "(검색어가 비어 있습니다.)"
        ctx.deps.tool_calls.append(f"search_notes:{clean_q[:24]}")
        if ctx.deps.on_tool_status:
            ctx.deps.on_tool_status(f"도구 실행: 단권화 노트 위치 확인 ({clean_q[:24]})...")
        retriever = get_retriever()
        res = await asyncio.to_thread(
            retriever.search,
            SearchRequest(
                query=clean_q,
                scope="note",
                subject=ctx.deps.subject,
                note_ids=ctx.deps.note_ids,
                top_k=max(1, min(6, int(top_k))),
                use_reranker=False,
            ),
        )
        ctx.deps.extra_hits.extend(res.hits)
        if not res.hits:
            return "(관련 단권화 노트가 없습니다.)"
        return "\n\n---\n\n".join(
            f"[STUDY_NOTE | note_id={h.source_id} | title={h.title} | section={h.heading_path}]\n{h.text}"
            for h in res.hits
        )

    @agent.tool
    async def run_python_check(
        ctx: RunContext[StudyAgentDeps],
        code: str,
        expected_answer: str = "",
    ) -> str:
        """코드 추적·논리회로·진법·부동소수점·캐시·알고리즘·OS/네트워크 계산을 로컬 Python 3 샌드박스에서 직접 실행해 검산합니다. 결과가 예상과 다르면 반드시 오류를 수정한 뒤 최종 답변을 작성하세요."""
        if not ctx.deps.enable_python_check:
            return "(Python 검산이 비활성화되어 있습니다.)"
        clean_code = (code or "").strip()
        if not clean_code:
            return "(실행할 Python 코드가 비어 있습니다.)"
        ctx.deps.tool_calls.append("python_check")
        if ctx.deps.on_tool_status:
            ctx.deps.on_tool_status("도구 실행: Python 3 샌드박스 실시간 검산 중...")
        res = await asyncio.to_thread(
            run_python_verification,
            clean_code,
            expected_answer.strip() or None,
        )
        ctx.deps.python_results.append(res)
        return (
            f"executed={res.executed}, exit_code={res.exit_code}, "
            f"matches_expected={res.matches_expected}, elapsed_ms={res.elapsed_ms}\n"
            f"stdout:\n{res.stdout or '(없음)'}\n"
            f"stderr:\n{res.stderr or '(없음)'}"
        )

    @agent.tool
    async def manage_study_note(
        ctx: RunContext[StudyAgentDeps],
        operation: str,
        target_note_title: str,
        section_heading: str = "",
        content_md: str = "",
        target_note_id: str | None = None,
        target_heading: str = "",
        find_text: str = "",
        replace_text: str = "",
        create_if_missing: bool = True,
        image_captures: list[dict[str, Any]] | None = None,
    ) -> str:
        """사용자가 명시적으로 단권화 노트에 추가·수정·치환·섹션 삭제 또는 PDF 페이지/영역 캡쳐 삽입을 요청했을 때만 호출합니다. 실행 전 자동 스냅샷이 저장됩니다."""
        ctx.deps.tool_calls.append(f"note:{operation}")
        if ctx.deps.on_tool_status:
            ctx.deps.on_tool_status(f"도구 실행: 단권화 노트 반영 중 ({operation})...")
        action_payload = {
            "should_save": True,
            "operation": operation,
            "target_note_id": target_note_id,
            "target_note_title": target_note_title,
            "create_if_missing": create_if_missing,
            "target_heading": target_heading,
            "section_heading": section_heading or ctx.deps.fallback_heading,
            "find_text": find_text,
            "replace_text": replace_text,
            "content_md": content_md,
            "image_captures": image_captures or [],
        }
        result = await asyncio.to_thread(
            execute_chat_note_action,
            action_payload,
            [],
            content_md,
            section_heading or ctx.deps.fallback_heading,
        )
        if result is None:
            return "(단권화 반영 작업이 수행되지 않았습니다.)"
        ctx.deps.note_action_result = result
        return (
            f"완료: note_id={result['note_id']}, title={result['note_title']}, "
            f"operation={result['operation']}, added_images={len(result.get('added_images', []))}, "
            f"revision_id={result.get('revision_id')}"
        )

    return agent


def _extract_usage_out(run_usage: Any, tool_calls: list[str]) -> TokenUsageOut:
    req_tok = int(getattr(run_usage, "input_tokens", None) or getattr(run_usage, "request_tokens", None) or 0)
    resp_tok = int(getattr(run_usage, "output_tokens", None) or getattr(run_usage, "response_tokens", None) or 0)
    tot_tok = int(getattr(run_usage, "total_tokens", None) or (req_tok + resp_tok))
    return TokenUsageOut(
        request_tokens=req_tok,
        response_tokens=resp_tok,
        total_tokens=tot_tok,
        tool_calls=list(dict.fromkeys(tool_calls)),
        harness="pydantic_ai",
    )


async def stream_study_agent_qa(
    system_prompt: str,
    user_text: str,
    deps: StudyAgentDeps,
    *,
    session_id: str = "",
    exclude_message_id: str | None = None,
    image_data_urls: list[str] | None = None,
    model_override: str | None = None,
    temperature: float = 0.15,
) -> AsyncIterator[dict[str, Any]]:
    """
    Run the Pydantic AI study harness with live tool calling + real-time token streaming!
    Yields:
      - {"type": "status", "message": "..."} (when tools run)
      - {"type": "delta", "text": "..."}
      - {"type": "done", "model_used": "...", "usage": TokenUsageOut}
    """
    has_images = bool(image_data_urls)
    chat_model, model_settings, display_model, _ = build_pydantic_chat_model(
        model_override=model_override,
        has_images=has_images,
        temperature=temperature,
    )
    history = load_session_history(session_id, exclude_message_id=exclude_message_id)
    user_prompt = build_pydantic_user_prompt(user_text, image_data_urls)

    status_queue: asyncio.Queue[str] = asyncio.Queue()
    deps.on_tool_status = lambda msg: status_queue.put_nowait(msg)

    agent = create_study_agent(system_prompt)
    limits = UsageLimits(request_limit=6)

    async with agent.run_stream(
        user_prompt,
        deps=deps,
        model=chat_model,
        model_settings=model_settings,
        message_history=history or None,
        usage_limits=limits,
    ) as stream_res:
        async for chunk in stream_res.stream_text(delta=True):
            while not status_queue.empty():
                yield {"type": "status", "message": status_queue.get_nowait()}
            if chunk:
                yield {"type": "delta", "text": str(chunk)}
        while not status_queue.empty():
            yield {"type": "status", "message": status_queue.get_nowait()}
        usage_out = _extract_usage_out(stream_res.usage(), deps.tool_calls)

    yield {"type": "done", "model_used": display_model, "usage": usage_out}


async def run_study_agent_qa(
    system_prompt: str,
    user_text: str,
    deps: StudyAgentDeps,
    *,
    session_id: str = "",
    exclude_message_id: str | None = None,
    image_data_urls: list[str] | None = None,
    model_override: str | None = None,
    temperature: float = 0.15,
) -> tuple[str, str, TokenUsageOut]:
    """Non-streaming Pydantic AI study agent run (for `/qa` and `Ragas` eval runner)."""
    has_images = bool(image_data_urls)
    chat_model, model_settings, display_model, _ = build_pydantic_chat_model(
        model_override=model_override,
        has_images=has_images,
        temperature=temperature,
    )
    history = load_session_history(session_id, exclude_message_id=exclude_message_id)
    user_prompt = build_pydantic_user_prompt(user_text, image_data_urls)

    agent = create_study_agent(system_prompt)
    res = await agent.run(
        user_prompt,
        deps=deps,
        model=chat_model,
        model_settings=model_settings,
        message_history=history or None,
        usage_limits=UsageLimits(request_limit=6),
    )
    usage_out = _extract_usage_out(res.usage(), deps.tool_calls)
    return str(res.output or "").strip(), display_model, usage_out
