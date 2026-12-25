from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import get_settings
from .http_utils import get_ssl_verify


JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)


def extract_json_object(text: str | None) -> dict[str, Any]:
    """Robustly parse a JSON object from LLM text, handling optional markdown fences."""
    raw = (text or "").strip()
    if not raw:
        raise ValueError("LLM 응답 본문(content)이 비어 있습니다.")

    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    m = JSON_FENCE_RE.search(raw)
    if m:
        try:
            parsed = json.loads(m.group(1))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    raise ValueError(f"LLM 응답에서 유효한 JSON 객체를 파싱할 수 없습니다: {raw[:240]}")


class OpenRouterClient:
    """
    OpenRouter (or any OpenAI-compatible) client locked to DeepSeek V4.1 Flash
    with provider.sort = 'price' to avoid peak surcharge routing, plus support
    for cross-family auditor models and reasoning-model safe JSON extraction.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.api_key = settings.openrouter_api_key
        self.base_url = settings.openrouter_base_url.rstrip("/")
        self.model = settings.openrouter_model
        self.provider_sort = settings.openrouter_provider_sort
        self.allow_fallbacks = settings.openrouter_allow_fallbacks
        self.timeout = settings.openrouter_timeout_seconds

    def build_payload(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        json_mode: bool = True,
        max_tokens: int = 4096,
        model_override: str | None = None,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        chosen_model = (model_override or self.model).strip()
        payload: dict[str, Any] = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if "openrouter.ai" in self.base_url:
            payload["provider"] = {
                "sort": self.provider_sort,
                "allow_fallbacks": self.allow_fallbacks,
            }
            if reasoning_effort:
                payload["reasoning"] = {"effort": reasoning_effort}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 4096,
        model_override: str | None = None,
        reasoning_effort: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        if not self.api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY가 설정되지 않았습니다. .env 파일에 OPENROUTER_API_KEY를 입력한 뒤 다시 시도하세요."
            )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://rag-notebook.local",
            "X-Title": "RAG-Notebook Platform",
        }

        cur_max_tokens = max_tokens
        cur_effort = reasoning_effort

        async with httpx.AsyncClient(
            verify=get_ssl_verify(),
            timeout=httpx.Timeout(self.timeout, connect=20.0),
        ) as client:
            for attempt in range(2):
                payload = self.build_payload(
                    messages=messages,
                    temperature=temperature,
                    json_mode=True,
                    max_tokens=cur_max_tokens,
                    model_override=model_override,
                    reasoning_effort=cur_effort,
                )
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"OpenRouter API 오류 (HTTP {resp.status_code}): {resp.text[:400]}"
                    )
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content")
                model_used = str(data.get("model") or model_override or self.model)

                if content and str(content).strip():
                    try:
                        return extract_json_object(str(content)), model_used
                    except ValueError:
                        if attempt == 0 and choice.get("finish_reason") == "length":
                            cur_max_tokens = max(cur_max_tokens * 2, 4096)
                            cur_effort = "low"
                            continue
                        raise

                # Reasoning model exhausted max_tokens before emitting content -> retry once with low effort & larger budget
                if attempt == 0:
                    cur_max_tokens = max(cur_max_tokens * 2, 4096)
                    cur_effort = "low"
                    continue

                # Final fallback: try extracting JSON if reasoning text included one
                reasoning_txt = msg.get("reasoning")
                if reasoning_txt:
                    return extract_json_object(str(reasoning_txt)), model_used

                raise RuntimeError(
                    f"LLM({model_used})가 빈 content를 반환했습니다 (finish_reason={choice.get('finish_reason')})."
                )

        raise RuntimeError("LLM 호출에 실패했습니다.")

    async def stream_text(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 4096,
        model_override: str | None = None,
        reasoning_effort: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Stream chat completion text deltas via OpenRouter SSE (`stream: true`).
        Yields:
          - {"type": "delta", "text": "..."}
          - {"type": "done", "model_used": "..."}
        """
        if not self.api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY가 설정되지 않았습니다. .env 파일에 OPENROUTER_API_KEY를 입력한 뒤 다시 시도하세요."
            )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://rag-notebook.local",
            "X-Title": "RAG-Notebook Platform",
        }
        payload = self.build_payload(
            messages=messages,
            temperature=temperature,
            json_mode=False,
            max_tokens=max_tokens,
            model_override=model_override,
            reasoning_effort=reasoning_effort,
        )
        payload["stream"] = True

        model_used = str(model_override or self.model)
        async with httpx.AsyncClient(
            verify=get_ssl_verify(),
            timeout=httpx.Timeout(self.timeout, connect=20.0),
        ) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise RuntimeError(
                        f"OpenRouter API 오류 (HTTP {resp.status_code}): {body.decode('utf-8', errors='ignore')[:400]}"
                    )
                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except Exception:
                        continue
                    if chunk.get("model"):
                        model_used = str(chunk["model"])
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content")
                    if text:
                        yield {"type": "delta", "text": str(text)}

        yield {"type": "done", "model_used": model_used}


def get_llm_client() -> OpenRouterClient:
    return OpenRouterClient()
