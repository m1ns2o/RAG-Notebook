from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import logging
import time
from typing import Literal, Sequence

import httpx
import numpy as np

from ...config import get_settings
from ..http_utils import get_ssl_verify
from .tokenizer import tokenize_for_fts

logger = logging.getLogger(__name__)

VOYAGE_MAX_BATCH = 96
VOYAGE_MAX_WORKERS = 5
OPENROUTER_EMBED_MAX_BATCH = 64
OPENROUTER_EMBED_MAX_WORKERS = 4


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    if mat.size == 0:
        return mat.astype(np.float32)
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / norms).astype(np.float32)


class EmbeddingService:
    """
    Unified Embedding Service supporting:
      - voyage: Asymmetric Voyage 4 API (voyage-4-large for documents, voyage-4-lite for queries)
      - openrouter: OpenRouter /embeddings API (e.g. qwen/qwen3-embedding-8b, mongodb/voyage-4-large)
      - sentence_transformers / onnx: Local CPU multilingual model (BAAI/bge-m3, KURE-v1, Qwen3-0.6B)
      - mock: Deterministic hashed token-projection vectors for fast unit tests / CI

    Gracefully falls back to local sentence_transformers if cloud API key is missing.
    """

    def __init__(self) -> None:
        self._model = None
        self._local_backend: str | None = None
        self._local_model_name: str | None = None
        self._warned_missing_key = False
        self._pooled_client: httpx.Client | None = None

    def _effective_backend(self) -> str:
        settings = get_settings()
        backend = settings.embedding_backend
        if backend == "voyage" and not settings.voyage_api_key:
            if not self._warned_missing_key:
                logger.warning(
                    "EMBEDDING_BACKEND=voyage selected but VOYAGE_API_KEY is empty; "
                    "falling back to local sentence_transformers (%s).",
                    settings.embedding_model,
                )
                self._warned_missing_key = True
            return "sentence_transformers"
        if backend == "openrouter" and not settings.openrouter_api_key:
            if not self._warned_missing_key:
                logger.warning(
                    "EMBEDDING_BACKEND=openrouter selected but OPENROUTER_API_KEY is empty; "
                    "falling back to local sentence_transformers (%s).",
                    settings.embedding_model,
                )
                self._warned_missing_key = True
            return "sentence_transformers"
        return backend

    def _ensure_local_loaded(self, backend: str) -> None:
        settings = get_settings()
        if (
            self._local_backend == backend
            and self._local_model_name == settings.embedding_model
            and self._model is not None
        ):
            return

        self._local_backend = backend
        self._local_model_name = settings.embedding_model

        from sentence_transformers import SentenceTransformer

        logger.info("Loading local embedding model %s (backend=%s)...", self._local_model_name, backend)
        if backend == "onnx":
            try:
                self._model = SentenceTransformer(
                    self._local_model_name,
                    backend="onnx",
                    device="cpu",
                )
            except Exception as exc:
                logger.warning("ONNX embedding load failed (%s); falling back to CPU torch.", exc)
                self._model = SentenceTransformer(self._local_model_name, device="cpu")
        else:
            self._model = SentenceTransformer(self._local_model_name, device="cpu")

        if hasattr(self._model, "max_seq_length"):
            self._model.max_seq_length = settings.embedding_max_length

    def _mock_embed(self, texts: Sequence[str], dim: int = 256) -> np.ndarray:
        """Deterministic bag-of-tokens + char-trigram projection for fast, meaningful test embeddings."""
        mat = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, txt in enumerate(texts):
            toks = tokenize_for_fts(txt).split()
            features = list(toks)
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

    def _post_with_retry(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict,
        timeout: int,
    ) -> dict:
        last_exc: Exception | None = None
        ssl_ctx = get_ssl_verify()
        pooled = self._pooled_client
        for attempt in range(4):
            try:
                if pooled is not None:
                    resp = pooled.post(url, headers=headers, json=payload)
                else:
                    with httpx.Client(timeout=timeout, verify=ssl_ctx) as tmp_client:
                        resp = tmp_client.post(url, headers=headers, json=payload)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    wait_s = min(8.0, 1.2 * (2**attempt))
                    logger.warning(
                        "Embedding API transient %s on %s; retrying in %.1fs...",
                        resp.status_code,
                        url,
                        wait_s,
                    )
                    time.sleep(wait_s)
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"Embedding API 오류 ({resp.status_code}): {resp.text[:300]}")
                return resp.json()
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(min(6.0, 1.0 * (2**attempt)))
                    continue
                raise RuntimeError(f"Embedding API 네트워크 오류: {exc}") from exc
        raise RuntimeError(f"Embedding API 호출 실패: {last_exc}")

    def _embed_voyage(
        self,
        texts: Sequence[str],
        input_type: Literal["document", "query"],
    ) -> np.ndarray:
        settings = get_settings()
        model = (
            settings.voyage_query_embedding_model
            if input_type == "query"
            else settings.voyage_document_embedding_model
        )
        url = f"{settings.voyage_base_url.rstrip('/')}/embeddings"
        headers = {
            "Authorization": f"Bearer {settings.voyage_api_key}",
            "Content-Type": "application/json",
        }

        clean_texts = [t if (t and t.strip()) else " " for t in texts]
        batches = [
            clean_texts[start : start + VOYAGE_MAX_BATCH]
            for start in range(0, len(clean_texts), VOYAGE_MAX_BATCH)
        ]

        ssl_ctx = get_ssl_verify()
        limits = httpx.Limits(
            max_connections=max(8, VOYAGE_MAX_WORKERS + 2),
            max_keepalive_connections=VOYAGE_MAX_WORKERS,
        )

        def _fetch_batch(batch: list[str]) -> list[list[float]]:
            payload: dict = {
                "input": batch,
                "model": model,
                "input_type": input_type,
                "truncation": True,
            }
            if settings.voyage_embedding_dimension > 0:
                payload["output_dimension"] = settings.voyage_embedding_dimension
            data = self._post_with_retry(
                url,
                headers=headers,
                payload=payload,
                timeout=settings.voyage_timeout_seconds,
            )
            items = sorted(data.get("data", []), key=lambda x: int(x.get("index", 0)))
            if len(items) != len(batch):
                raise RuntimeError(
                    f"Voyage 응답 벡터 수 불일치: 요청 {len(batch)}건, 응답 {len(items)}건"
                )
            return [item["embedding"] for item in items]

        all_vecs: list[list[float]] = []
        with httpx.Client(
            timeout=settings.voyage_timeout_seconds,
            verify=ssl_ctx,
            limits=limits,
        ) as client:
            prev_client = self._pooled_client
            self._pooled_client = client
            try:
                if len(batches) <= 1:
                    for b in batches:
                        all_vecs.extend(_fetch_batch(b))
                else:
                    workers = min(VOYAGE_MAX_WORKERS, len(batches))
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        futures = [pool.submit(_fetch_batch, b) for b in batches]
                        for fut in futures:
                            all_vecs.extend(fut.result())
            finally:
                self._pooled_client = prev_client

        return _l2_normalize(np.asarray(all_vecs, dtype=np.float32))

    def _embed_openrouter(
        self,
        texts: Sequence[str],
        input_type: Literal["document", "query"],
    ) -> np.ndarray:
        settings = get_settings()
        url = f"{settings.openrouter_base_url.rstrip('/')}/embeddings"
        headers = {
            "Authorization": f"Bearer {settings.openrouter_api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://rag-notebook.local",
            "X-Title": "RAG-Notebook Platform",
        }
        model = settings.openrouter_embedding_model
        is_qwen = "qwen3-embedding" in model.lower()

        clean_texts = []
        for t in texts:
            s = t if (t and t.strip()) else " "
            if is_qwen and input_type == "query":
                s = f"Instruct: Given a study question, retrieve relevant passages from textbooks and notes.\nQuery: {s}"
            clean_texts.append(s)

        batches = [
            clean_texts[start : start + OPENROUTER_EMBED_MAX_BATCH]
            for start in range(0, len(clean_texts), OPENROUTER_EMBED_MAX_BATCH)
        ]

        ssl_ctx = get_ssl_verify()
        limits = httpx.Limits(
            max_connections=max(6, OPENROUTER_EMBED_MAX_WORKERS + 2),
            max_keepalive_connections=OPENROUTER_EMBED_MAX_WORKERS,
        )

        def _fetch_batch(batch: list[str]) -> list[list[float]]:
            payload: dict = {
                "model": model,
                "input": batch,
            }
            if settings.openrouter_embedding_dimension > 0:
                payload["dimensions"] = settings.openrouter_embedding_dimension
            data = self._post_with_retry(
                url,
                headers=headers,
                payload=payload,
                timeout=settings.openrouter_timeout_seconds,
            )
            items = sorted(data.get("data", []), key=lambda x: int(x.get("index", 0)))
            return [item["embedding"] for item in items]

        all_vecs: list[list[float]] = []
        with httpx.Client(
            timeout=settings.openrouter_timeout_seconds,
            verify=ssl_ctx,
            limits=limits,
        ) as client:
            prev_client = self._pooled_client
            self._pooled_client = client
            try:
                if len(batches) <= 1:
                    for b in batches:
                        all_vecs.extend(_fetch_batch(b))
                else:
                    workers = min(OPENROUTER_EMBED_MAX_WORKERS, len(batches))
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        futures = [pool.submit(_fetch_batch, b) for b in batches]
                        for fut in futures:
                            all_vecs.extend(fut.result())
            finally:
                self._pooled_client = prev_client

        return _l2_normalize(np.asarray(all_vecs, dtype=np.float32))

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed document/note chunks (uses high-precision document model in asymmetric backends)."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        backend = self._effective_backend()
        if backend == "mock":
            return self._mock_embed(texts)
        if backend == "voyage":
            return self._embed_voyage(texts, input_type="document")
        if backend == "openrouter":
            return self._embed_openrouter(texts, input_type="document")

        self._ensure_local_loaded(backend)
        settings = get_settings()
        vecs = self._model.encode(
            list(texts),
            batch_size=settings.embedding_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a search query (uses fast compatible query model in asymmetric backends)."""
        backend = self._effective_backend()
        if backend == "mock":
            return self._mock_embed([query])[0]
        if backend == "voyage":
            return self._embed_voyage([query], input_type="query")[0]
        if backend == "openrouter":
            return self._embed_openrouter([query], input_type="query")[0]

        self._ensure_local_loaded(backend)
        settings = get_settings()
        kwargs: dict = {
            "batch_size": 1,
            "normalize_embeddings": True,
            "show_progress_bar": False,
            "convert_to_numpy": True,
        }
        if "qwen3-embedding" in settings.embedding_model.lower():
            kwargs["prompt_name"] = "query"
        try:
            vecs = self._model.encode([query], **kwargs)
        except TypeError:
            kwargs.pop("prompt_name", None)
            vecs = self._model.encode([query], **kwargs)
        return np.asarray(vecs[0], dtype=np.float32)


_embedder_singleton: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    global _embedder_singleton
    if _embedder_singleton is None:
        _embedder_singleton = EmbeddingService()
    return _embedder_singleton


def reset_embedding_service() -> None:
    global _embedder_singleton
    _embedder_singleton = None
