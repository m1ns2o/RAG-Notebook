#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if [[ -f ".env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

BIND_HOST="${BIND_HOST:-127.0.0.1}"
PORT="${PORT:-8765}"

if [[ ! -f "frontend/dist/index.html" ]]; then
  echo "[StudyRAG] Building frontend bundle..."
  (cd frontend && pnpm install --frozen-lockfile && pnpm build)
fi

if [[ ! -x "backend/.venv/bin/python" ]]; then
  echo "[StudyRAG] Creating Python 3.12 virtualenv..."
  python3 -m venv backend/.venv
  backend/.venv/bin/pip install --upgrade pip
  backend/.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu \
    torch fastapi "uvicorn[standard]" python-multipart pydantic pydantic-settings \
    httpx truststore pymupdf rapidfuzz kiwipiepy numpy Pillow onnxruntime sentence-transformers
fi

echo "[StudyRAG] Starting server on http://${BIND_HOST}:${PORT}"
cd backend
exec .venv/bin/uvicorn app.main:app --host "$BIND_HOST" --port "$PORT"
