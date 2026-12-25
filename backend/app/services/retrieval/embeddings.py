from __future__ import annotations

import hashlib
import logging
from typing import Sequence

import numpy as np

from ...config import get_settings
from .tokenizer import tokenize_for_fts

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Local CPU multilingual embedding service (default: BAAI/bge-m3).
    Supports:
      - sentence_transformers (PyTorch CPU / ONNX backend)
      - mock (deterministic hashed token-projection vectors for fast unit tests / CI)
    """

    def __init__(self) -> None:
        self._model = None
        self._backend: str | None = None
        self._model_name: str | None = None

    def _ensure_loaded(self) -> None:
        settings = get_settings()
        if self._backend == settings.embedding_backend and self._model_name == settings.embedding_model:
            if self._backend == "mock" or self._model is not None:
                return

        self._backend = settings.embedding_backend
        self._model_name = settings.embedding_model

        if self._backend == "mock":
            self._model = None
            return

        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model %s (backend=%s)...", self._model_name, self._backend)
        if self._backend == "onnx":
            try:
                self._model = SentenceTransformer(
                    self._model_name,
                    backend="onnx",
                    device="cpu",
                )
            except Exception as exc:
                logger.warning("ONNX embedding load failed (%s); falling back to CPU torch.", exc)
                self._model = SentenceTransformer(self._model_name, device="cpu")
        else:
            self._model = SentenceTransformer(self._model_name, device="cpu")

        if hasattr(self._model, "max_seq_length"):
            self._model.max_seq_length = settings.embedding_max_length

    def _mock_embed(self, texts: Sequence[str], dim: int = 256) -> np.ndarray:
        """Deterministic bag-of-tokens + char-trigram projection for fast, meaningful test embeddings."""
        mat = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, txt in enumerate(texts):
            toks = tokenize_for_fts(txt).split()
            features = list(toks)
            # Add character trigrams for Korean/English fuzzy similarity in tests
            compact = "".join(txt.lower().split())
            for i in range(max(0, len(compact) - 2)):
                features.append(compact[i : i + 3])
            for feat in features:
                h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(h[:4], "little") % dim
                sign = 1.0 if (h[4] & 1) == 0 else -1.0
                mat[row_idx, idx] += sign
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 1e-8:
                mat[row_idx] /= norm
        return mat

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        self._ensure_loaded()
        settings = get_settings()
        if self._backend == "mock":
            return self._mock_embed(texts)

        vecs = self._model.encode(
            list(texts),
            batch_size=settings.embedding_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


_embedder_singleton: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    global _embedder_singleton
    if _embedder_singleton is None:
        _embedder_singleton = EmbeddingService()
    return _embedder_singleton


def reset_embedding_service() -> None:
    global _embedder_singleton
    _embedder_singleton = None
