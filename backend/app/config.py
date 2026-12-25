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

    # Local Embeddings & Reranker
    embedding_backend: Literal["sentence_transformers", "onnx", "mock"] = Field(
        default="sentence_transformers", alias="EMBEDDING_BACKEND"
    )
    embedding_model: str = Field(default="BAAI/bge-m3", alias="EMBEDDING_MODEL")
    embedding_batch_size: int = Field(default=16, alias="EMBEDDING_BATCH_SIZE")
    embedding_max_length: int = Field(default=1024, alias="EMBEDDING_MAX_LENGTH")

    reranker_enabled: bool = Field(default=True, alias="RERANKER_ENABLED")
    reranker_backend: Literal["onnx", "sentence_transformers", "none"] = Field(
        default="onnx", alias="RERANKER_BACKEND"
    )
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
