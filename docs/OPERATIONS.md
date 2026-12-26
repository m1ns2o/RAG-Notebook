# RAG-Notebook 운영·Debian 배포·백업 가이드

## 1. 아키텍처 요약

- **경량 API-First 구성:** `FastAPI /api/v1` + `React/TipTap/PDF.js` + `SQLite WAL/FTS5` 단일 서버(포트 `8765`)
- **로컬 대형 ML 모델 없음:** PyTorch/ONNX 대신 **Voyage AI 비대칭 임베딩(`voyage-4-large` / `voyage-4-lite`) + `rerank-3`** API와 `kiwipiepy` 한국어 형태소 BM25(FTS5)를 결합해 **N100 8GB RAM 이상 Debian 미니PC**에서도 쾌적하게 동작합니다.
- **P0 원본 PDF 사이드뷰어:** 모든 블록을 `{doc_id, page, text, block_type, bbox}` 정규화 좌표로 저장하며 HTTP Range(206) + 로컬 한글 CMap + `mix-blend-mode: multiply` 형광펜 하이라이트를 지원합니다.
- **아이패드 네이티브 확장성:** `PdfViewerBridge`([pdfBridge.ts](../frontend/src/lib/pdfBridge.ts))와 `ETag`/`X-File-SHA256` API가 내장되어 추후 SwiftUI `WKWebView + PDFKit` 하이브리드 전환이 가능합니다. ([IPAD_NATIVE_BRIDGE.md](./IPAD_NATIVE_BRIDGE.md))

---

## 2. `.env` 환경 변수 설정 (API 키 분리, 하드코딩 금지)

프로젝트 루트에서 `.env.example`을 `.env`로 복사해 키를 입력합니다.

```bash
cp .env.example .env
chmod 600 .env
```

| 변수명 | 기본값 | 설명 |
| --- | --- | --- |
| `BIND_HOST` | `127.0.0.1` | 바인딩 주소. **절대 `0.0.0.0` 공개 금지.** `127.0.0.1`(`tailscale serve` 권장) 또는 Tailscale IP(`100.x.y.z`) |
| `PORT` | `8765` | 단일 오리진(API + 정적 프론트) 포트 |
| `OPENROUTER_API_KEY` | *(필수)* | OpenRouter API 키 (`DeepSeek V4.1 Flash`, `GLM-5.3`, `Solar Pro 4` 등 · `provider.sort="price"` 고정) |
| `GEMINI_API_KEY` | *(선택/추천)* | Google AI Studio 공식 API 키 (입력 시 `Gemini Helium` · `4 Neon` · `4 Carbon` · `3.1 Flash-Lite`를 구글 월 크레딧으로 직접 호출) |
| `OPENROUTER_MODEL` | `deepseek/deepseek-v4.1-flash-1214` | 기본 메인 LLM |
| `OPENROUTER_AUDITOR_MODEL` | `z-ai/glm-5.3-flash` | 기본 교차검증 모델 (UI 팝오버에서 `gemini/gemini-helium` 등으로 즉시 전환 가능) |
| `CROSS_VERIFY_DEFAULT` | `true` | 교차검증 기본 활성화 여부 |
| `OCR_PROVIDER` | `glm_ocr` | 스캔/복합 PDF OCR 엔진 (`glm_ocr` \| `llamaparse` \| `mistral_ocr`) |
| `ZAI_API_KEY` | *(스캔 PDF용)* | Z.ai GLM-OCR API 키 (디지털 텍스트 PDF는 로컬 `PyMuPDF`로 무료 처리) |
| `VOYAGE_API_KEY` | *(필수)* | Voyage AI 임베딩(`voyage-4-large`/`4-lite`) + 리랭커(`rerank-3`) API 키 |
| `EMBEDDING_BACKEND` | `voyage` | 임베딩 백엔드 (`voyage` \| `openrouter`) |
| `RERANKER_BACKEND` | `voyage` | 2차 리랭커 백엔드 (`voyage` \| `openrouter` \| `none`) |

---

## 3. Debian 12/13 미니PC 배포 (원클릭 설치 권장)

### A. 네이티브 `systemd` 원클릭 설치 (가장 가볍고 권장)

Debian 미니PC에 SSH로 접속한 뒤 아래 순서대로 실행합니다:

```bash
# 1. 저장소 클론 (원하는 경로: 예 ~/RAG-Notebook 또는 /opt/rag-notebook)
git clone https://github.com/m1ns2o/RAG-Notebook.git
cd RAG-Notebook

# 2. 원클릭 설치 (python3-venv, Node 22, pnpm, rclone, 프론트 빌드, systemd 자동 등록)
bash deploy/install-debian.sh

# 3. API 키 입력 후 서비스 재시작
nano .env
sudo systemctl restart rag-notebook
```

**서비스 관리 및 업데이트**
```bash
# 상태 / 실시간 로그 확인
sudo systemctl status rag-notebook
sudo journalctl -u rag-notebook -f

# 최신 코드 1줄 수동 업데이트 (git pull + 백엔드/프론트 재빌드 + 재시작 + 헬스체크)
bash deploy/update-debian.sh

# (선택) GitHub main push 시 1분 이내 자동 반영 타이머 켜기 / 끄기
bash deploy/enable-autoupdate-debian.sh
# 로그: sudo journalctl -u rag-notebook-autoupdate -n 20 --no-pager
# 중지: sudo systemctl disable --now rag-notebook-autoupdate.timer

# 중지 / 시작
sudo systemctl stop rag-notebook
sudo systemctl start rag-notebook
```

### B. 기존 Windows PC의 `data/` (PDF · DB)를 Debian 미니PC로 옮기기

Windows에서 이미 인덱싱해 둔 PDF·단권화 노트(`data/study.db`, `data/pdfs/`, `data/crops/`)를 그대로 옮기려면:

```bash
# Debian 미니PC에서 서비스 잠시 중지
sudo systemctl stop rag-notebook

# Windows PowerShell에서 scp로 data 폴더 복사 (Tailscale IP 또는 로컬 IP 사용)
scp -r C:\Users\m1ns2o\Desktop\surfsense\data <debian_user>@<미니PC_IP>:~/RAG-Notebook/

# Debian 미니PC에서 서비스 재시작
sudo systemctl start rag-notebook
```

### C. Docker Compose로 배포하고 싶은 경우 (대안)

```bash
cp .env.example .env && nano .env
docker compose -f deploy/docker-compose.yml up -d --build
docker compose -f deploy/docker-compose.yml logs -f
```

---

## 4. Tailscale 사설망 HTTPS 접속 (PC / 맥북 / 아이패드 Safari)

외부 공유기 포트포워딩이나 `0.0.0.0` 공개 바인딩 없이 **Tailscale 사설망 전용**으로 접속합니다.

1. **Debian 미니PC에 Tailscale 설치 (미설치 시):**
   ```bash
   curl -fsSL https://tailscale.com/install.sh | sh
   sudo tailscale up
   ```
2. **HTTPS 자동 인증서 연결 (`tailscale serve`, 권장):**
   ```bash
   sudo tailscale serve --bg http://127.0.0.1:8765
   tailscale serve status
   ```
   - 출력되는 `https://<호스트명>.<tailnet>.ts.net` 주소로 PC/맥북/아이패드 Safari에서 접속합니다.
   - 해제 시: `sudo tailscale serve --https=443 off`
3. **직접 Tailscale IP 접속 (대안):**
   - `.env`에서 `BIND_HOST=<미니PC의 100.x.y.z>`로 변경 → `sudo systemctl restart rag-notebook` → `http://100.x.y.z:8765` 접속.

---

## 5. Google Drive 매일 자동 백업 (Debian · `rclone` + `systemd timer`)

실행 중인 SQLite WAL DB(`data/study.db`)를 `sqlite3.backup()` 핫 스냅샷 + 무결성 검사(`PRAGMA integrity_check`) 후 Google Drive로 증분 백업합니다. (`install-debian.sh`가 `rclone` 설치와 서비스 유닛 생성을 이미 끝내둡니다.)

### 1) `rclone` Google Drive 연결 (최초 1회)
```bash
rclone config
# n (New remote) -> 이름: gdrive -> Storage: drive (Google Drive)
# 헤드리스 미니PC인 경우: "Use web browser to automatically authenticate?" -> n 선택 후
# 안내되는 rclone authorize 명령을 로컬 PC에서 실행해 토큰 붙여넣기
```

### 2) 수동 테스트 & 매일 새벽 3시 타이머 활성화
```bash
# 수동 1회 테스트
~/RAG-Notebook/backend/.venv/bin/python deploy/backup_to_gdrive.py

# 매일 새벽 3시 자동 백업 활성화
sudo systemctl enable --now rag-notebook-backup.timer
systemctl list-timers rag-notebook-backup.timer
```

### 3) 복구 방법
```bash
sudo systemctl stop rag-notebook
rclone copyto gdrive:RAG-Notebook-Backup/latest/study.db ~/RAG-Notebook/data/study.db
rclone sync gdrive:RAG-Notebook-Backup/pdfs ~/RAG-Notebook/data/pdfs
rclone sync gdrive:RAG-Notebook-Backup/crops ~/RAG-Notebook/data/crops
sudo systemctl start rag-notebook
```

---

## 6. 내부 관리 도구 (CLI · MCP 서버)

- **CLI (`backend/cli.py`):** PDF 일괄 인제스트(`ingest`), 전체 재임베딩(`reindex`), 무손실 병합(`merge`), 300DPI 크롭(`crop`), OCR 비교(`ocr-benchmark`)
- **MCP 서버 (`backend/mcp_server.py`):** Stdio JSON-RPC 2.0 외부 에이전트 연동용

---

## 7. Windows 로컬 개발 실행 (참고)

```powershell
.\deploy\start-windows.ps1
```
