from __future__ import annotations

import logging
from typing import Sequence

from ...config import get_settings

logger = logging.getLogger(__name__)


class RerankerService:
    """
    2nd-stage Cross-Encoder reranker (default: BAAI/bge-reranker-v2-m3).
    Tries ONNX CPU first (fast on 4800U / Intel Ultra), gracefully falls back to
    sentence-transformers CrossEncoder or disables cleanly in mock mode.
    """

    def __init__(self) -> None:
        self._cross_encoder = None
        self._ort_model = None
        self._ort_tokenizer = None
        self._initialized = False
        self._available = False

    def _ensure_loaded(self) -> None:
        settings = get_settings()
        if self._initialized:
            return
        self._initialized = True

        if (
            not settings.reranker_enabled
            or settings.reranker_backend == "none"
            or settings.embedding_backend == "mock"
        ):
            self._available = False
            return

        if settings.reranker_backend == "onnx":
            try:
                from optimum.onnxruntime import ORTModelForSequenceClassification
                from transformers import AutoTokenizer

                logger.info("Loading ONNX reranker %s...", settings.reranker_onnx_model)
                self._ort_tokenizer = AutoTokenizer.from_pretrained(settings.reranker_onnx_model)
                self._ort_model = ORTModelForSequenceClassification.from_pretrained(
                    settings.reranker_onnx_model
                )
                self._available = True
                return
            except Exception as exc:
                logger.info(
                    "ONNX reranker unavailable (%s); trying sentence-transformers CrossEncoder.",
                    exc,
                )

        try:
            from sentence_transformers import CrossEncoder

            logger.info("Loading CrossEncoder reranker %s...", settings.reranker_model)
            self._cross_encoder = CrossEncoder(settings.reranker_model, device="cpu")
            self._available = True
        except Exception as exc:
            logger.warning("Reranker unavailable (%s); continuing with RRF scores.", exc)
            self._available = False

    def score_pairs(self, query: str, passages: Sequence[str]) -> list[float] | None:
        if not passages:
            return []
        self._ensure_loaded()
        if not self._available:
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
            # Sigmoid to [0, 1]
            scores = 1.0 / (1.0 + np.exp(-logits))
            return [float(s) for s in scores]

        if self._cross_encoder is not None:
            pairs = [(query, p) for p in passages]
            scores = self._cross_encoder.predict(pairs, show_progress_bar=False)
            return [float(s) for s in scores]

        return None


_reranker_singleton: RerankerService | None = None


def get_reranker_service() -> RerankerService:
    global _reranker_singleton
    if _reranker_singleton is None:
        _reranker_singleton = RerankerService()
    return _reranker_singleton


def reset_reranker_service() -> None:
    global _reranker_singleton
    _reranker_singleton = None
