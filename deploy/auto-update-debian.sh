#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# RAG-Notebook — Safe GitOps Pull Auto-Updater for Debian (systemd timer)
# - Uses flock to prevent overlapping runs
# - Exits silently in <1s when origin/main has no new commits
# - Reinstalls Python deps / rebuilds frontend ONLY when relevant files changed
# - Restarts rag-notebook.service ONLY after build succeeds
# =============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_USER="${RAG_NOTEBOOK_USER:-$(stat -c '%U' "$REPO_ROOT" 2>/dev/null || id -un)}"
LOCK_FILE="/tmp/rag-notebook-autoupdate.lock"

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
  exit 0
fi

run_as_owner() {
  if [[ "$(id -u)" -eq 0 && "$RUN_USER" != "root" ]]; then
    sudo -u "$RUN_USER" -H bash -lc "$1"
  else
    bash -lc "$1"
  fi
}

cd "$REPO_ROOT"

# Fetch silently; exit cleanly on transient network hiccup
run_as_owner "cd '${REPO_ROOT}' && git fetch origin main --quiet" || exit 0

LOCAL_SHA="$(run_as_owner "cd '${REPO_ROOT}' && git rev-parse HEAD")"
REMOTE_SHA="$(run_as_owner "cd '${REPO_ROOT}' && git rev-parse origin/main")"

if [[ "$LOCAL_SHA" == "$REMOTE_SHA" ]]; then
  exit 0
fi

echo "[RAG-Notebook AutoUpdate] New commit detected: ${LOCAL_SHA:0:7} -> ${REMOTE_SHA:0:7}"

CHANGED_FILES="$(run_as_owner "cd '${REPO_ROOT}' && git diff --name-only '${LOCAL_SHA}' '${REMOTE_SHA}'")"

run_as_owner "cd '${REPO_ROOT}' && git pull --ff-only origin main"

if echo "$CHANGED_FILES" | grep -q '^backend/pyproject\.toml$'; then
  echo "[RAG-Notebook AutoUpdate] backend/pyproject.toml changed -> syncing Python deps..."
  run_as_owner "cd '${REPO_ROOT}' && backend/.venv/bin/pip install --no-cache-dir ./backend"
fi

if echo "$CHANGED_FILES" | grep -q '^frontend/'; then
  echo "[RAG-Notebook AutoUpdate] frontend/ changed -> rebuilding production bundle..."
  run_as_owner "cd '${REPO_ROOT}/frontend' && (pnpm install --frozen-lockfile || pnpm install --force) && pnpm build"
fi

SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then
  SUDO="sudo"
fi

echo "[RAG-Notebook AutoUpdate] Restarting rag-notebook.service..."
$SUDO systemctl restart rag-notebook.service

sleep 2
PORT_VAL="$(grep -E '^PORT=' "${REPO_ROOT}/.env" 2>/dev/null | tail -n1 | cut -d= -f2 | tr -d '[:space:]' || true)"
PORT_VAL="${PORT_VAL:-8765}"
HOST_VAL="$(grep -E '^BIND_HOST=' "${REPO_ROOT}/.env" 2>/dev/null | tail -n1 | cut -d= -f2 | tr -d '[:space:]' || true)"
HOST_VAL="${HOST_VAL:-127.0.0.1}"

if curl -fsS "http://${HOST_VAL}:${PORT_VAL}/api/v1/health" >/dev/null 2>&1; then
  echo "[RAG-Notebook AutoUpdate] [OK] Live at ${REMOTE_SHA:0:7}"
else
  echo "[RAG-Notebook AutoUpdate] [WARN] Service restarted; check journalctl -u rag-notebook"
fi
