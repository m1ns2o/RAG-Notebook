#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# RAG-Notebook — Debian 12/13 미니PC 원클릭 설치 & systemd 서비스 등록 스크립트
# 사용법:
#   git clone https://github.com/m1ns2o/RAG-Notebook.git
#   cd RAG-Notebook
#   bash deploy/install-debian.sh
# =============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_USER="${SUDO_USER:-$(id -un)}"
RUN_GROUP="$(id -gn "$RUN_USER")"

echo "================================================================"
echo " RAG-Notebook Debian 배포 설치"
echo " - 경로: ${REPO_ROOT}"
echo " - 실행 계정: ${RUN_USER}:${RUN_GROUP}"
echo "================================================================"

SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then
  SUDO="sudo"
fi

echo "[1/6] Debian 시스템 패키지 설치 (python3-venv, git, curl, rclone)..."
$SUDO apt-get update -y
$SUDO apt-get install -y --no-install-recommends \
  ca-certificates curl git python3 python3-venv python3-pip rclone

echo "[2/6] Node.js 22 & pnpm 확인..."
NEED_NODE=1
if command -v node >/dev/null 2>&1; then
  NODE_MAJOR="$(node -v | sed 's/^v//' | cut -d. -f1)"
  if [[ "${NODE_MAJOR:-0}" -ge 20 ]]; then
    NEED_NODE=0
  fi
fi
if [[ "$NEED_NODE" -eq 1 ]]; then
  echo "  -> Node.js 22 LTS 설치 중..."
  if [[ -n "$SUDO" ]]; then
    curl -fsSL https://deb.nodesource.com/setup_22.x | $SUDO -E bash -
  else
    curl -fsSL https://deb.nodesource.com/setup_22.x | bash -
  fi
  $SUDO apt-get install -y nodejs
fi

if ! command -v pnpm >/dev/null 2>&1; then
  echo "  -> pnpm 설치 중..."
  if command -v corepack >/dev/null 2>&1; then
    ($SUDO corepack enable && corepack prepare pnpm@latest --activate) || $SUDO npm install -g pnpm
  else
    $SUDO npm install -g pnpm
  fi
fi

echo "[3/6] .env 파일 확인..."
if [[ ! -f "${REPO_ROOT}/.env" ]]; then
  cp "${REPO_ROOT}/.env.example" "${REPO_ROOT}/.env"
  chown "${RUN_USER}:${RUN_GROUP}" "${REPO_ROOT}/.env" || true
  chmod 600 "${REPO_ROOT}/.env" || true
  echo "  -> .env.example을 복사해 .env를 생성했습니다. API 키를 입력해 주세요!"
else
  chmod 600 "${REPO_ROOT}/.env" || true
  echo "  -> 기존 .env 유지"
fi

echo "[4/6] Python 가상환경 생성 및 경량 백엔드 패키지 설치..."
run_as_user() {
  if [[ "$(id -u)" -eq 0 && "$RUN_USER" != "root" ]]; then
    sudo -u "$RUN_USER" -H bash -lc "$1"
  else
    bash -lc "$1"
  fi
}

run_as_user "cd '${REPO_ROOT}' && \
  (test -x backend/.venv/bin/python || python3 -m venv backend/.venv) && \
  backend/.venv/bin/pip install --upgrade pip && \
  backend/.venv/bin/pip install --no-cache-dir -e ./backend"

echo "[5/6] 프론트엔드 프로덕션 빌드 (PDF.js CMap 포함)..."
run_as_user "cd '${REPO_ROOT}/frontend' && (pnpm install --frozen-lockfile || pnpm install --force) && pnpm build"

chmod +x "${REPO_ROOT}/deploy/start-linux.sh" \
         "${REPO_ROOT}/deploy/install-debian.sh" \
         "${REPO_ROOT}/deploy/update-debian.sh" \
         "${REPO_ROOT}/deploy/backup_to_gdrive.py"

echo "[6/6] systemd 서비스 등록 (rag-notebook.service)..."
$SUDO tee /etc/systemd/system/rag-notebook.service >/dev/null <<EOF
[Unit]
Description=RAG-Notebook Source-Grounded Study Platform
After=network-online.target tailscaled.service
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
Group=${RUN_GROUP}
WorkingDirectory=${REPO_ROOT}
ExecStart=${REPO_ROOT}/deploy/start-linux.sh
Restart=on-failure
RestartSec=5
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
EOF

# Google Drive 일일 백업 systemd 유닛도 현재 계정/경로로 템플릿 갱신 (자동 활성화는 rclone 설정 후)
$SUDO tee /etc/systemd/system/rag-notebook-backup.service >/dev/null <<EOF
[Unit]
Description=RAG-Notebook Daily Google Drive Backup (rclone)
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
User=${RUN_USER}
Group=${RUN_GROUP}
WorkingDirectory=${REPO_ROOT}
ExecStart=${REPO_ROOT}/backend/.venv/bin/python ${REPO_ROOT}/deploy/backup_to_gdrive.py
Nice=10
IOSchedulingClass=idle
EOF

$SUDO cp "${REPO_ROOT}/deploy/rag-notebook-backup.timer" /etc/systemd/system/rag-notebook-backup.timer

$SUDO systemctl daemon-reload
$SUDO systemctl enable --now rag-notebook.service

sleep 2
PORT_VAL="$(grep -E '^PORT=' "${REPO_ROOT}/.env" 2>/dev/null | tail -n1 | cut -d= -f2 | tr -d '[:space:]' || true)"
PORT_VAL="${PORT_VAL:-8765}"
HOST_VAL="$(grep -E '^BIND_HOST=' "${REPO_ROOT}/.env" 2>/dev/null | tail -n1 | cut -d= -f2 | tr -d '[:space:]' || true)"
HOST_VAL="${HOST_VAL:-127.0.0.1}"

echo ""
echo "================================================================"
if curl -fsS "http://${HOST_VAL}:${PORT_VAL}/api/v1/health" >/dev/null 2>&1; then
  echo " [완료] RAG-Notebook 서버가 정상 기동되었습니다!"
else
  echo " [안내] 서비스가 시작 중입니다. 로그 확인: sudo journalctl -u rag-notebook -n 30"
fi
echo ""
echo " 다음 3단계만 마무리하면 아이패드에서 바로 접속할 수 있습니다:"
echo "  1) API 키 입력 (아직 안 넣었다면):"
echo "       nano ${REPO_ROOT}/.env"
echo "       sudo systemctl restart rag-notebook"
echo ""
echo "  2) Tailscale HTTPS 사설망 연결 (권장 · 아이패드 Safari 최적):"
echo "       sudo tailscale serve --bg http://127.0.0.1:${PORT_VAL}"
echo ""
echo "  3) (선택) Google Drive 매일 새벽 3시 자동 백업 활성화:"
echo "       rclone config   # 리모트 이름: gdrive"
echo "       sudo systemctl enable --now rag-notebook-backup.timer"
echo "================================================================"
