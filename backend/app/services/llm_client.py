from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import get_settings
from .http_utils import get_ssl_verify


JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)

TEXT_ONLY_MODEL_PREFIXES = ("deepseek/", "upstage/")
MULTIMODAL_DEEPSEEK_MODELS = (
    "deepseek/deepseek-v4.1-flash-eco",
    "deepseek/deepseek-v4.1-flash-ultrafast",
    "deepseek/deepseek-flash",
)


def is_text_only_model(model_id: str | None) -> bool:
    m = (model_id or "").strip().lower()
    if m in MULTIMODAL_DEEPSEEK_MODELS:
        return False
    return any(m.startswith(p) for p in TEXT_ONLY_MODEL_PREFIXES)


def has_image_content(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    return True
    return False


def build_user_message_content(
    text: str,
    image_data_urls: list[str] | None = None,
) -> str | list[dict[str, Any]]:
    """Build standard OpenAI/Gemini-compatible text or multimodal user content."""
    clean_imgs = [u for u in (image_data_urls or []) if u]
    if not clean_imgs:
        return text
    parts: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for url in clean_imgs:
        parts.append({"type": "image_url", "image_url": {"url": url}})
    return parts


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
    Unified LLM client supporting:
      1) OpenRouter (DeepSeek V4.1 Flash, GLM, Claude, GPT, Qwen, Solar) with provider.sort='price'
      2) Direct Google AI Studio Official Gemini API (`GEMINI_API_KEY`) for `gemini/*` or `gemini-*`
         models (Gemini Helium, Gemini 4 Neon, Gemini 4 Carbon, Gemini 3.1 Flash-Lite) so Google
         monthly API credits are billed directly without OpenRouter intermediary.
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.api_key = settings.openrouter_api_key
        self.base_url = settings.openrouter_base_url.rstrip("/")
        self.gemini_api_key = settings.gemini_api_key
        self.gemini_base_url = settings.gemini_base_url.rstrip("/")
        self.opengateway_api_key = settings.opengateway_api_key
        self.opengateway_base_url = settings.opengateway_base_url.rstrip("/")
        self.opengateway_deepseek_model = settings.opengateway_deepseek_model.strip() or "deepseek/deepseek-v4.1-flash-eco"
        self.model = settings.openrouter_model
        self.provider_sort = settings.openrouter_provider_sort
        self.allow_fallbacks = settings.openrouter_allow_fallbacks
        self.timeout = settings.openrouter_timeout_seconds

    @staticmethod
    def is_gemini_direct_model(model_id: str | None) -> bool:
        m = (model_id or "").strip().lower()
        return m.startswith("gemini/") or m.startswith("gemini-")

    def is_opengateway_direct_model(self, model_id: str | None) -> bool:
        m = (model_id or self.model).strip().lower()
        return bool(self.opengateway_api_key) and m.startswith("deepseek/")

    def resolve_effective_model(self, model_override: str | None) -> str:
        """
        Normalize DeepSeek model IDs cleanly across OpenGateway vs OpenRouter:
          - When OPENGATEWAY_API_KEY is set: legacy `deepseek/deepseek-v4.1-flash-1214` maps automatically
            to `OPENGATEWAY_DEEPSEEK_MODEL` (`deepseek/deepseek-v4.1-flash-eco`).
          - When OPENGATEWAY_API_KEY is empty: OpenGateway-only IDs (`-eco`, `-ultrafast`, `-santa`)
            gracefully fall back to `deepseek/deepseek-v4.1-flash-1214` on OpenRouter.
        """
        chosen = (model_override or self.model).strip()
        low = chosen.lower()
        if self.opengateway_api_key and low == "deepseek/deepseek-v4.1-flash-1214":
            return self.opengateway_deepseek_model
        if not self.opengateway_api_key and low in (
            "deepseek/deepseek-v4.1-flash-eco",
            "deepseek/deepseek-v4.1-flash-ultrafast",
            "deepseek/deepseek-v4.1-flash-santa",
        ):
            return "deepseek/deepseek-v4.1-flash-1214"
        return chosen

    @staticmethod
    def strip_gemini_prefix(model_id: str) -> str:
        m = model_id.strip()
        return m[7:] if m.lower().startswith("gemini/") else m

    def pick_vision_model(
        self,
        model_override: str | None,
        avoid_model: str | None = None,
    ) -> str:
        """If the requested model is text-only (e.g. OpenRouter DeepSeek/Solar), route cleanly to a vision-capable model."""
        chosen = self.resolve_effective_model(model_override)
        if not is_text_only_model(chosen):
            return chosen
        avoid = (avoid_model or "").strip().lower()
        candidates: list[str] = []
        if self.gemini_api_key:
            candidates.append("gemini/gemini-helium")
        if self.opengateway_api_key:
            candidates.append(self.opengateway_deepseek_model)
        if self.api_key:
            candidates.extend(["z-ai/glm-5.3", "openai/gpt-6-luna-pro", "anthropic/claude-haiku-5.5"])
        for cand in candidates:
            if avoid and cand.lower() == avoid:
                continue
            return cand
        return candidates[0] if candidates else chosen

    def _resolve_endpoint(self, model_override: str | None) -> tuple[str, dict[str, str], bool, str]:
        chosen = self.resolve_effective_model(model_override)
        if self.is_gemini_direct_model(chosen):
            if not self.gemini_api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY가 설정되지 않았습니다. .env 파일에 Google AI Studio 공식 GEMINI_API_KEY를 입력한 뒤 서버를 재시작하세요."
                )
            headers = {
                "Authorization": f"Bearer {self.gemini_api_key}",
                "Content-Type": "application/json",
            }
            return self.gemini_base_url, headers, True, chosen

        if self.is_opengateway_direct_model(chosen):
            headers = {
                "Authorization": f"Bearer {self.opengateway_api_key}",
                "Content-Type": "application/json",
            }
            return self.opengateway_base_url, headers, False, chosen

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
        return self.base_url, headers, False, chosen

    def build_payload(
        self,
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        json_mode: bool = True,
        max_tokens: int | None = None,
        model_override: str | None = None,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        chosen_model = self.resolve_effective_model(model_override)
        is_gemini = self.is_gemini_direct_model(chosen_model)
        is_opengateway = self.is_opengateway_direct_model(chosen_model)
        wire_model = self.strip_gemini_prefix(chosen_model) if is_gemini else chosen_model

        payload: dict[str, Any] = {
            "model": wire_model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        elif not is_gemini and not is_opengateway and "openrouter.ai" in self.base_url:
            # Generous safety cap (32K) while avoiding OpenRouter 64K+ in-flight reservation holds
            payload["max_tokens"] = 32768
        if is_gemini:
            if reasoning_effort:
                payload["reasoning_effort"] = reasoning_effort
        elif is_opengateway:
            # OpenGateway uses clean OpenAI Chat Completions payload (no OpenRouter `provider` block)
            pass
        elif "openrouter.ai" in self.base_url:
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
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int | None = None,
        model_override: str | None = None,
        reasoning_effort: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        effective_model = (
            self.pick_vision_model(model_override)
            if has_image_content(messages)
            else model_override
        )
        endpoint_base, headers, is_gemini, chosen_raw = self._resolve_endpoint(effective_model)
        is_opengateway = self.is_opengateway_direct_model(chosen_raw)
        provider_label = (
            "Gemini 공식 API"
            if is_gemini
            else ("OpenGateway API" if is_opengateway else "OpenRouter API")
        )

        cur_max_tokens = max_tokens
        cur_effort = reasoning_effort

        async with httpx.AsyncClient(
            verify=get_ssl_verify(),
            timeout=httpx.Timeout(self.timeout, connect=20.0),
        ) as client:
            for attempt in range(3):
                payload = self.build_payload(
                    messages=messages,
                    temperature=temperature,
                    json_mode=True,
                    max_tokens=cur_max_tokens,
                    model_override=effective_model,
                    reasoning_effort=cur_effort,
                )
                resp = await client.post(
                    f"{endpoint_base}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                if resp.status_code == 402 and "in_flight_budget_exhausted" in resp.text and attempt < 2:
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"{provider_label} 오류 (HTTP {resp.status_code}): {resp.text[:400]}"
                    )
                data = resp.json()
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content")
                returned_model = str(data.get("model") or payload["model"])
                model_used = (
                    f"gemini/{self.strip_gemini_prefix(returned_model)}"
                    if is_gemini
                    else str(data.get("model") or chosen_raw)
                )

                if content and str(content).strip():
                    try:
                        return extract_json_object(str(content)), model_used
                    except ValueError:
                        if attempt == 0 and choice.get("finish_reason") == "length":
                            cur_max_tokens = None
                            cur_effort = "low"
                            continue
                        raise

                # Reasoning model exhausted budget before emitting content -> retry once with low effort & no artificial cap
                if attempt == 0:
                    cur_max_tokens = None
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
        messages: list[dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int | None = None,
        model_override: str | None = None,
        reasoning_effort: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """
        Stream chat completion text deltas via OpenRouter or Google Gemini Official OpenAI-compatible SSE (`stream: true`).
        Yields:
          - {"type": "delta", "text": "..."}
          - {"type": "done", "model_used": "..."}
        """
        effective_model = (
            self.pick_vision_model(model_override)
            if has_image_content(messages)
            else model_override
        )
        endpoint_base, headers, is_gemini, chosen_raw = self._resolve_endpoint(effective_model)
        is_opengateway = self.is_opengateway_direct_model(chosen_raw)
        provider_label = (
            "Gemini 공식 API"
            if is_gemini
            else ("OpenGateway API" if is_opengateway else "OpenRouter API")
        )

        payload = self.build_payload(
            messages=messages,
            temperature=temperature,
            json_mode=False,
            max_tokens=max_tokens,
            model_override=effective_model,
            reasoning_effort=reasoning_effort,
        )
        payload["stream"] = True

        model_used = (
            f"gemini/{self.strip_gemini_prefix(chosen_raw)}"
            if is_gemini
            else chosen_raw
        )
        async with httpx.AsyncClient(
            verify=get_ssl_verify(),
            timeout=httpx.Timeout(self.timeout, connect=20.0),
        ) as client:
            async with client.stream(
                "POST",
                f"{endpoint_base}/chat/completions",
                headers=headers,
                json=payload,
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise RuntimeError(
                        f"{provider_label} 오류 (HTTP {resp.status_code}): {body.decode('utf-8', errors='ignore')[:400]}"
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
                        rm = str(chunk["model"])
                        model_used = (
                            f"gemini/{self.strip_gemini_prefix(rm)}"
                            if is_gemini
                            else rm
                        )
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
