#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# RAG-Notebook — Debian 미니PC 1줄 업데이트 스크립트
# 사용법: bash deploy/update-debian.sh
# =============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/4] 최신 코드 가져오기 (git pull)..."
git pull --ff-only

echo "[2/4] 백엔드 의존성 동기화..."
backend/.venv/bin/pip install --no-cache-dir -e ./backend

echo "[3/4] 프론트엔드 재빌드..."
(cd frontend && (pnpm install --frozen-lockfile || pnpm install --force) && pnpm build)
git rev-parse HEAD > frontend/dist/.built-sha

echo "[4/4] systemd 서비스 재시작 및 헬스체크..."
SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then
  SUDO="sudo"
fi
$SUDO systemctl restart rag-notebook.service
sleep 2

PORT_VAL="$(grep -E '^PORT=' .env 2>/dev/null | tail -n1 | cut -d= -f2 | tr -d '[:space:]' || true)"
PORT_VAL="${PORT_VAL:-8765}"
HOST_VAL="$(grep -E '^BIND_HOST=' .env 2>/dev/null | tail -n1 | cut -d= -f2 | tr -d '[:space:]' || true)"
HOST_VAL="${HOST_VAL:-127.0.0.1}"

curl -fsS "http://${HOST_VAL}:${PORT_VAL}/api/v1/health" && echo ""
echo "[완료] RAG-Notebook 업데이트 완료!"
