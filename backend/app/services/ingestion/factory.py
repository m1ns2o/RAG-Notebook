from __future__ import annotations

from ...config import get_settings
from ...models import OcrProviderType
from .base import BaseOCRAdapter
from .glm_ocr import GLMOCRAdapter
from .llamaparse import LlamaParseAdapter
from .mistral_ocr import MistralOCRAdapter


def get_ocr_adapter(provider: OcrProviderType | None = None) -> BaseOCRAdapter:
    chosen = provider or get_settings().ocr_provider
    if chosen == "glm_ocr":
        return GLMOCRAdapter()
    if chosen == "llamaparse":
        return LlamaParseAdapter()
    if chosen == "mistral_ocr":
        return MistralOCRAdapter()
    raise ValueError(f"지원하지 않는 OCR 프로바이더입니다: {chosen}")
