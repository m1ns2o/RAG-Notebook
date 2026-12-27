from __future__ import annotations

import logging
import mimetypes
from pathlib import Path

from fastapi import FastAPI, HTTPException

# Ensure app.* INFO logs (e.g. ingestion stage timings) appear in systemd/journalctl
_app_logger = logging.getLogger("app")
if not _app_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s - %(message)s"))
    _app_logger.addHandler(_handler)
_app_logger.setLevel(logging.INFO)
_app_logger.propagate = False

# Ensure Windows OS registry does not serve .mjs ES modules as text/plain (breaks PDF.js worker!)
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("application/wasm", ".wasm")
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import REPO_ROOT, get_settings
from .db import get_db
from .routers import documents, notes, ocr_benchmark, pdf_tools, search, study, taxonomy


def create_app() -> FastAPI:
    settings = get_settings()
    settings.ensure_dirs()
    get_db()

    app = FastAPI(
        title="RAG-Notebook — 원본 출처 중심 임용 RAG 학습·단권화 플랫폼",
        version="0.1.0",
        openapi_url="/api/v1/openapi.json",
        docs_url="/api/v1/docs",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_origin_regex=r"^https?://(100\.\d+\.\d+\.\d+|localhost|127\.0\.0\.1|[a-zA-Z0-9\-]+\.ts\.net)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Accept-Ranges", "Content-Range", "Content-Length", "ETag", "X-File-SHA256"],
    )

    @app.get("/api/v1/health")
    def health() -> dict:
        active_embed_model = (
            settings.voyage_document_embedding_model
            if settings.embedding_backend == "voyage" and settings.voyage_api_key
            else (
                settings.openrouter_embedding_model
                if settings.embedding_backend == "openrouter" and settings.openrouter_api_key
                else settings.embedding_model
            )
        )
        active_query_embed_model = (
            settings.voyage_query_embedding_model
            if settings.embedding_backend == "voyage" and settings.voyage_api_key
            else active_embed_model
        )
        active_reranker_model = (
            settings.voyage_rerank_model
            if settings.reranker_backend == "voyage" and settings.voyage_api_key
            else (
                settings.openrouter_rerank_model
                if settings.reranker_backend == "openrouter" and settings.openrouter_api_key
                else settings.reranker_model
            )
        )
        return {
            "status": "ok",
            "api_version": "v1",
            "bind_host": settings.bind_host,
            "port": settings.port,
            "llm_model": settings.openrouter_model,
            "auditor_model": settings.openrouter_auditor_model,
            "cross_verify_default": settings.cross_verify_default,
            "llm_provider_sort": settings.openrouter_provider_sort,
            "ocr_provider": settings.ocr_provider,
            "embedding_model": active_embed_model,
            "embedding_query_model": active_query_embed_model,
            "embedding_backend": settings.embedding_backend,
            "reranker_enabled": settings.reranker_enabled,
            "reranker_backend": settings.reranker_backend,
            "reranker_model": active_reranker_model,
            "keys_configured": {
                "openrouter": bool(settings.openrouter_api_key),
                "gemini": bool(settings.gemini_api_key),
                "opengateway": bool(settings.opengateway_api_key),
                "voyage": bool(settings.voyage_api_key),
                "zai_glm_ocr": bool(settings.zai_api_key),
                "llamaparse": bool(settings.llamaparse_api_key),
                "mistral_ocr": bool(settings.mistral_api_key),
            },
        }

    app.include_router(documents.router)
    app.include_router(taxonomy.router)
    app.include_router(search.router)
    app.include_router(notes.router)
    app.include_router(study.router)
    app.include_router(pdf_tools.router)
    app.include_router(ocr_benchmark.router)

    # Single-origin static SPA serving when frontend/dist exists
    frontend_dist = REPO_ROOT / "frontend" / "dist"
    if frontend_dist.exists():
        assets_dir = frontend_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}")
        def serve_spa(full_path: str):
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API endpoint not found")
            candidate = frontend_dist / full_path
            if full_path and candidate.is_file():
                return FileResponse(str(candidate))
            return FileResponse(
                str(frontend_dist / "index.html"),
                headers={
                    "Cache-Control": "no-cache, no-store, must-revalidate",
                    "Pragma": "no-cache",
                    "Expires": "0",
                },
            )

    return app


app = create_app()
