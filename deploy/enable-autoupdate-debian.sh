#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# RAG-Notebook — Enable 1-minute GitOps Pull Auto-Update Timer on Debian
# 사용법: bash deploy/enable-autoupdate-debian.sh
# 해제법: sudo systemctl disable --now rag-notebook-autoupdate.timer
# =============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OWNER_USER="${SUDO_USER:-$(stat -c '%U' "$REPO_ROOT" 2>/dev/null || id -un)}"

SUDO=""
if [[ "$(id -u)" -ne 0 ]]; then
  SUDO="sudo"
fi

chmod +x "${REPO_ROOT}/deploy/auto-update-debian.sh" \
         "${REPO_ROOT}/deploy/enable-autoupdate-debian.sh"

$SUDO tee /etc/systemd/system/rag-notebook-autoupdate.service >/dev/null <<EOF
[Unit]
Description=RAG-Notebook GitOps Auto-Update from GitHub origin/main
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
User=root
WorkingDirectory=${REPO_ROOT}
Environment=RAG_NOTEBOOK_USER=${OWNER_USER}
ExecStart=${REPO_ROOT}/deploy/auto-update-debian.sh
Nice=10
IOSchedulingClass=idle
EOF

$SUDO cp "${REPO_ROOT}/deploy/rag-notebook-autoupdate.timer" /etc/systemd/system/rag-notebook-autoupdate.timer
$SUDO systemctl daemon-reload
$SUDO systemctl enable --now rag-notebook-autoupdate.timer

echo "================================================================"
echo " [완료] RAG-Notebook 자동 업데이트 타이머(1분 주기) 활성화!"
echo " - 이제 GitHub main에 push하면 1분 이내에 자동 반영됩니다."
echo " - 로그 확인: journalctl -u rag-notebook-autoupdate -n 20 --no-pager"
echo " - 타이머 상태: systemctl list-timers rag-notebook-autoupdate.timer"
echo " - 비활성화: systemctl disable --now rag-notebook-autoupdate.timer"
echo "================================================================"
