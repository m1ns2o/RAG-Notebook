from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(REPO_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Network & Storage
    bind_host: str = Field(default="127.0.0.1", alias="BIND_HOST")
    port: int = Field(default=8765, alias="PORT")
    data_dir: str = Field(default=str(REPO_ROOT / "data"), alias="DATA_DIR")
    allowed_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173,http://127.0.0.1:8765",
        alias="ALLOWED_ORIGINS",
    )

    # OpenRouter LLM (DeepSeek V4.1 Flash single model, price sort locked)
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1", alias="OPENROUTER_BASE_URL"
    )
    openrouter_model: str = Field(
        default="deepseek/deepseek-v4.1-flash-1214", alias="OPENROUTER_MODEL"
    )
    openrouter_auditor_model: str = Field(
        default="z-ai/glm-5.3-flash", alias="OPENROUTER_AUDITOR_MODEL"
    )
    cross_verify_default: bool = Field(
        default=True, alias="CROSS_VERIFY_DEFAULT"
    )
    openrouter_provider_sort: str = Field(
        default="price", alias="OPENROUTER_PROVIDER_SORT"
    )
    openrouter_allow_fallbacks: bool = Field(
        default=True, alias="OPENROUTER_ALLOW_FALLBACKS"
    )
    openrouter_timeout_seconds: int = Field(
        default=120, alias="OPENROUTER_TIMEOUT_SECONDS"
    )
    agentic_planner_model: str = Field(
        default="deepseek/deepseek-v4.1-flash-1214", alias="AGENTIC_PLANNER_MODEL"
    )
    agentic_max_sub_queries: int = Field(default=5, alias="AGENTIC_MAX_SUB_QUERIES")
    agentic_top_k: int = Field(default=14, alias="AGENTIC_TOP_K")

    # Google AI Studio Official Gemini Direct API (uses your $10/mo Google credit directly)
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai",
        alias="GEMINI_BASE_URL",
    )

    # OpenGateway Direct API (ultra-low-cost DeepSeek V4.1 Flash Eco / Ultrafast; other models stay on OpenRouter)
    opengateway_api_key: str = Field(default="", alias="OPENGATEWAY_API_KEY")
    opengateway_base_url: str = Field(
        default="https://apis.opengateway.ai/v1",
        alias="OPENGATEWAY_BASE_URL",
    )
    opengateway_deepseek_model: str = Field(
        default="deepseek/deepseek-v4.1-flash-eco",
        alias="OPENGATEWAY_DEEPSEEK_MODEL",
    )

    # OCR Adapters
    ocr_provider: Literal["glm_ocr", "llamaparse", "mistral_ocr"] = Field(
        default="glm_ocr", alias="OCR_PROVIDER"
    )
    zai_api_key: str = Field(default="", alias="ZAI_API_KEY")
    zai_layout_parsing_url: str = Field(
        default="https://api.z.ai/api/paas/v4/layout_parsing",
        alias="ZAI_LAYOUT_PARSING_URL",
    )
    glm_ocr_model: str = Field(default="glm-ocr", alias="GLM_OCR_MODEL")
    glm_ocr_max_pages_per_batch: int = Field(
        default=100, alias="GLM_OCR_MAX_PAGES_PER_BATCH"
    )
    glm_ocr_max_mb_per_batch: int = Field(
        default=45, alias="GLM_OCR_MAX_MB_PER_BATCH"
    )

    llamaparse_api_key: str = Field(default="", alias="LLAMAPARSE_API_KEY")
    llamaparse_tier: str = Field(default="cost_effective", alias="LLAMAPARSE_TIER")

    mistral_api_key: str = Field(default="", alias="MISTRAL_API_KEY")
    mistral_ocr_model: str = Field(
        default="mistral-ocr-latest", alias="MISTRAL_OCR_MODEL"
    )

    # Embeddings & Reranker (Voyage AI Asymmetric API / OpenRouter API / Local CPU)
    embedding_backend: Literal[
        "voyage", "openrouter", "sentence_transformers", "onnx", "mock"
    ] = Field(default="voyage", alias="EMBEDDING_BACKEND")
    embedding_model: str = Field(default="BAAI/bge-m3", alias="EMBEDDING_MODEL")
    embedding_batch_size: int = Field(default=16, alias="EMBEDDING_BATCH_SIZE")
    embedding_max_length: int = Field(default=1024, alias="EMBEDDING_MAX_LENGTH")

    # Voyage AI (Asymmetric shared vector space: voyage-4-large docs + voyage-4-lite queries + rerank-3)
    voyage_api_key: str = Field(default="", alias="VOYAGE_API_KEY")
    voyage_base_url: str = Field(
        default="https://api.voyageai.com/v1", alias="VOYAGE_BASE_URL"
    )
    voyage_document_embedding_model: str = Field(
        default="voyage-4-large", alias="VOYAGE_DOCUMENT_EMBEDDING_MODEL"
    )
    voyage_query_embedding_model: str = Field(
        default="voyage-4-lite", alias="VOYAGE_QUERY_EMBEDDING_MODEL"
    )
    voyage_embedding_dimension: int = Field(
        default=1024, alias="VOYAGE_EMBEDDING_DIMENSION"
    )
    voyage_rerank_model: str = Field(default="rerank-3", alias="VOYAGE_RERANK_MODEL")
    voyage_timeout_seconds: int = Field(default=60, alias="VOYAGE_TIMEOUT_SECONDS")

    # Optional OpenRouter Embedding / Rerank models (when EMBEDDING_BACKEND=openrouter / RERANKER_BACKEND=openrouter)
    openrouter_embedding_model: str = Field(
        default="qwen/qwen3-embedding-8b", alias="OPENROUTER_EMBEDDING_MODEL"
    )
    openrouter_embedding_dimension: int = Field(
        default=1024, alias="OPENROUTER_EMBEDDING_DIMENSION"
    )
    openrouter_rerank_model: str = Field(
        default="mongodb/rerank-3", alias="OPENROUTER_RERANK_MODEL"
    )

    reranker_enabled: bool = Field(default=True, alias="RERANKER_ENABLED")
    reranker_backend: Literal[
        "voyage", "openrouter", "onnx", "sentence_transformers", "none"
    ] = Field(default="voyage", alias="RERANKER_BACKEND")
    reranker_model: str = Field(
        default="BAAI/bge-reranker-v2-m3", alias="RERANKER_MODEL"
    )
    reranker_onnx_model: str = Field(
        default="onnx-community/bge-reranker-v2-m3-ONNX", alias="RERANKER_ONNX_MODEL"
    )
    reranker_top_k_candidates: int = Field(
        default=24, alias="RERANKER_TOP_K_CANDIDATES"
    )
    omp_num_threads: int = Field(default=4, alias="OMP_NUM_THREADS")

    # Python Verification Sandbox
    python_sandbox_timeout_seconds: int = Field(
        default=5, alias="PYTHON_SANDBOX_TIMEOUT_SECONDS"
    )
    python_sandbox_max_output_bytes: int = Field(
        default=65536, alias="PYTHON_SANDBOX_MAX_OUTPUT_BYTES"
    )
    python_sandbox_max_memory_mb: int = Field(
        default=512, alias="PYTHON_SANDBOX_MAX_MEMORY_MB"
    )

    @property
    def data_path(self) -> Path:
        p = Path(self.data_dir)
        if not p.is_absolute():
            p = (REPO_ROOT / p).resolve()
        return p

    @property
    def pdfs_dir(self) -> Path:
        return self.data_path / "pdfs"

    @property
    def crops_dir(self) -> Path:
        return self.data_path / "crops"

    @property
    def chat_images_dir(self) -> Path:
        return self.data_path / "chat_images"

    @property
    def chat_attachments_dir(self) -> Path:
        return self.data_path / "chat_attachments"

    @property
    def merged_dir(self) -> Path:
        return self.data_path / "merged"

    @property
    def tmp_dir(self) -> Path:
        return self.data_path / "tmp"

    @property
    def db_path(self) -> Path:
        return self.data_path / "study.db"

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    def ensure_dirs(self) -> None:
        for d in (
            self.data_path,
            self.pdfs_dir,
            self.crops_dir,
            self.chat_images_dir,
            self.chat_attachments_dir,
            self.merged_dir,
            self.tmp_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("OMP_NUM_THREADS", str(self.omp_num_threads))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_dirs()
    return settings
