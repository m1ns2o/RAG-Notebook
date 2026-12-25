from __future__ import annotations

import logging
import time
from typing import Sequence

import httpx

from ...config import get_settings
from ..http_utils import get_ssl_verify

logger = logging.getLogger(__name__)


class RerankerService:
    """
    2nd-stage Cross-Encoder reranker supporting:
      - voyage: Voyage AI /v1/rerank API (default: rerank-3 — 32K, top NDCG@10, 0 local RAM)
      - openrouter: OpenRouter /api/v1/rerank API (e.g. mongodb/rerank-3, cohere/rerank-5-pro)
      - onnx / sentence_transformers: Local CPU Cross-Encoder (BAAI/bge-reranker-v2-m3)
      - none: Disabled (RRF scores only)

    Gracefully falls back to local reranker (or RRF) if cloud API key is missing or transiently unreachable.
    """

    def __init__(self) -> None:
        self._cross_encoder = None
        self._ort_model = None
        self._ort_tokenizer = None
        self._local_initialized = False
        self._local_available = False
        self._warned_missing_key = False

    def _ensure_local_loaded(self) -> None:
        if self._local_initialized:
            return
        self._local_initialized = True
        settings = get_settings()

        if settings.embedding_backend == "mock":
            self._local_available = False
            return

        if settings.reranker_backend in ("onnx", "voyage", "openrouter"):
            try:
                from optimum.onnxruntime import ORTModelForSequenceClassification
                from transformers import AutoTokenizer

                logger.info("Loading local ONNX reranker %s...", settings.reranker_onnx_model)
                self._ort_tokenizer = AutoTokenizer.from_pretrained(settings.reranker_onnx_model)
                self._ort_model = ORTModelForSequenceClassification.from_pretrained(
                    settings.reranker_onnx_model
                )
                self._local_available = True
                return
            except Exception as exc:
                logger.info(
                    "ONNX reranker unavailable (%s); trying sentence-transformers CrossEncoder.",
                    exc,
                )

        try:
            from sentence_transformers import CrossEncoder

            logger.info("Loading local CrossEncoder reranker %s...", settings.reranker_model)
            self._cross_encoder = CrossEncoder(settings.reranker_model, device="cpu")
            self._local_available = True
        except Exception as exc:
            logger.warning("Local reranker unavailable (%s); continuing with RRF scores.", exc)
            self._local_available = False

    def _score_cloud_rerank(
        self,
        url: str,
        headers: dict[str, str],
        model: str,
        query: str,
        passages: Sequence[str],
        timeout: int,
    ) -> list[float] | None:
        payload = {
            "model": model,
            "query": query,
            "documents": [p if (p and p.strip()) else " " for p in passages],
            "truncation": True,
        }
        ssl_ctx = get_ssl_verify()
        for attempt in range(3):
            try:
                with httpx.Client(timeout=timeout, verify=ssl_ctx) as client:
                    resp = client.post(url, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.0 * (2**attempt))
                    continue
                if resp.status_code >= 400:
                    logger.warning(
                        "Cloud rerank API error (%s) on %s: %s",
                        resp.status_code,
                        url,
                        resp.text[:200],
                    )
                    return None
                data = resp.json()
                items = data.get("data") or data.get("results") or []
                if not items:
                    return None
                scores = [0.0] * len(passages)
                for item in items:
                    idx = int(item.get("index", -1))
                    if 0 <= idx < len(scores):
                        scores[idx] = float(item.get("relevance_score", 0.0))
                return scores
            except Exception as exc:
                if attempt < 2:
                    time.sleep(0.8 * (2**attempt))
                    continue
                logger.warning("Cloud rerank request failed (%s); falling back.", exc)
                return None
        return None

    def _score_local(self, query: str, passages: Sequence[str]) -> list[float] | None:
        self._ensure_local_loaded()
        if not self._local_available:
            return None

        if self._ort_model is not None and self._ort_tokenizer is not None:
            import numpy as np

            inputs = self._ort_tokenizer(
                [query] * len(passages),
                list(passages),
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="np",
            )
            outputs = self._ort_model(**inputs)
            logits = np.asarray(outputs.logits)
            if logits.ndim == 2:
                logits = logits[:, 0]
            scores = 1.0 / (1.0 + np.exp(-logits))
            return [float(s) for s in scores]

        if self._cross_encoder is not None:
            pairs = [(query, p) for p in passages]
            scores = self._cross_encoder.predict(pairs, show_progress_bar=False)
            return [float(s) for s in scores]

        return None

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float] | None:
        if not passages:
            return []
        settings = get_settings()
        if not settings.reranker_enabled or settings.reranker_backend == "none":
            return None
        if settings.embedding_backend == "mock" and settings.reranker_backend not in ("voyage", "openrouter"):
            return None

        if settings.reranker_backend == "voyage":
            if settings.voyage_api_key:
                scores = self._score_cloud_rerank(
                    url=f"{settings.voyage_base_url.rstrip('/')}/rerank",
                    headers={
                        "Authorization": f"Bearer {settings.voyage_api_key}",
                        "Content-Type": "application/json",
                    },
                    model=settings.voyage_rerank_model,
                    query=query,
                    passages=passages,
                    timeout=settings.voyage_timeout_seconds,
                )
                if scores is not None:
                    return scores
                logger.warning("Voyage rerank returned None; falling back to RRF scores.")
                return None
            if not self._warned_missing_key:
                logger.warning(
                    "RERANKER_BACKEND=voyage selected but VOYAGE_API_KEY is empty; "
                    "falling back to local reranker."
                )
                self._warned_missing_key = True
            return self._score_local(query, passages)

        if settings.reranker_backend == "openrouter":
            if settings.openrouter_api_key:
                scores = self._score_cloud_rerank(
                    url=f"{settings.openrouter_base_url.rstrip('/')}/rerank",
                    headers={
                        "Authorization": f"Bearer {settings.openrouter_api_key}",
                        "Content-Type": "application/json",
                        "HTTP-Referer": "https://rag-notebook.local",
                        "X-Title": "RAG-Notebook Platform",
                    },
                    model=settings.openrouter_rerank_model,
                    query=query,
                    passages=passages,
                    timeout=settings.openrouter_timeout_seconds,
                )
                if scores is not None:
                    return scores
                return None
            return self._score_local(query, passages)

        return self._score_local(query, passages)


_reranker_singleton: RerankerService | None = None


def get_reranker_service() -> RerankerService:
    global _reranker_singleton
    if _reranker_singleton is None:
        _reranker_singleton = RerankerService()
    return _reranker_singleton


def reset_reranker_service() -> None:
    global _reranker_singleton
    _reranker_singleton = None
