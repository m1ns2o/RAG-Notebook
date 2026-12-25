# RAG-Notebook 운영·배포·확장 가이드

## 1. 아키텍처 결정 사유

초기 검토안(① SurfSense 포크, ② SurfSense 백엔드 + 커스텀 뷰어, ③ 경량 자체 RAG 웹앱) 중 **③ API-First 경량 맞춤 RAG 웹앱 (`FastAPI /api/v1` + `React/TipTap/PDF.js` + `SQLite WAL/FTS5` + 검증된 오픈소스 RAG 모델)**을 채택했습니다.

- **P0 네이티브 지원:** SurfSense는 추출 마크다운 라인(`start_line`/`end_line`) 중심이지만, 본 플랫폼은 처음부터 모든 블록을 `{doc_id, page, text, block_type, bbox}` 정규화 좌표 스키마로 저장하고 상시 마운트 `PDF.js` 뷰어에서 즉시 페이지 점프 + `bbox` 오버레이(및 텍스트 레이어 폴백)를 수행합니다.
- **단권화 통합 RAG:** TipTap 노션급 에디터의 Atomic `CitationChip` / `CropCard` / `WikiLink` 노드를 통해 편집 후에도 원본 PDF `bbox` 링크가 유지되며, 저장 즉시 참고자료 PDF와 동일한 하이브리드 검색 인덱스에 증분 반영됩니다.
- **오픈소스 최상급 검색 품질:** `kiwipiepy` 한국어 형태소 BM25(FTS5) + `BAAI/bge-m3` 다국어 임베딩 + RRF + `BAAI/bge-reranker-v2-m3` 2차 Cross-Encoder 리랭커를 투명하게 결합했습니다.
- **아이패드 네이티브 확장성:** 백엔드 `/api/v1` + `ETag`/`X-File-SHA256`/`Range 206` + 프론트엔드 `PdfViewerBridge`를 내장해 추후 맥북 Xcode에서 얇은 SwiftUI(`WKWebView + Apple PDFKit`) 앱을 붙일 때 기존 코드를 수정할 필요가 없습니다. ([IPAD_NATIVE_BRIDGE.md](./IPAD_NATIVE_BRIDGE.md) 참고)

---

## 2. `.env` 환경 변수 설정 (API 키 분리, 하드코딩 금지)

프로젝트 루트에서 `.env.example`을 `.env`로 복사한 뒤 키를 입력합니다.

```bash
cp .env.example .env
```

| 변수명 | 기본값 | 설명 |
| --- | --- | --- |
| `BIND_HOST` | `127.0.0.1` | 바인딩 주소. **절대 `0.0.0.0` 공개 금지.** `127.0.0.1`(권장, `tailscale serve` 연동) 또는 Tailscale IP(`100.x.y.z`) 지정 |
| `PORT` | `8765` | 단일 오리진(API + 정적 프론트) 서비스 포트 |
| `OPENROUTER_API_KEY` | *(비어 있음)* | OpenRouter API 키 (DeepSeek V4.1 Flash 호출용) |
| `OPENROUTER_MODEL` | `deepseek/deepseek-v4.1-flash` | 1차 생성 LLM 모델 ID (`deepseek/deepseek-v4.1-flash-1017` 등 스냅샷 고정 가능) |
| `OPENROUTER_AUDITOR_MODEL` | `z-ai/glm-5.3-flash` | 2차 이종 교차 검증(오개념 감수) 메인 모델 (`qwen/qwen3.8-flash`, `upstage/solar-pro-4-contributor` 등 UI에서 전환 가능) |
| `CROSS_VERIFY_DEFAULT` | `true` | Q&A 시 2모델 교차 감수 기본 활성화 여부 |
| `OPENROUTER_PROVIDER_SORT` | `price` | 피크 할증 회피용 최저가 프로바이더 라우팅 고정 |
| `OCR_PROVIDER` | `glm_ocr` | 기본 클라우드 OCR 어댑터 (`glm_ocr` \| `llamaparse` \| `mistral_ocr`) |
| `ZAI_API_KEY` | *(비어 있음)* | 1순위 Z.ai GLM-OCR API 키 |
| `GLM_OCR_MAX_PAGES_PER_BATCH` | `100` | GLM-OCR 자동 분할 페이지 상한 |
| `GLM_OCR_MAX_MB_PER_BATCH` | `45` | GLM-OCR 자동 분할 용량 상한(50MB 제한 대비 안전 마진) |
| `LLAMAPARSE_API_KEY` | *(비어 있음)* | 대체1 LlamaParse API 키 (`Cost-effective`, `granular_bboxes`) |
| `MISTRAL_API_KEY` | *(비어 있음)* | 대체2 Mistral OCR 4.1 API 키 |
| `EMBEDDING_BACKEND` | `sentence_transformers` | `sentence_transformers` \| `onnx` \| `mock`(테스트 전용) |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | 로컬 CPU 다국어 임베딩 모델 |
| `RERANKER_ENABLED` | `true` | 2차 Cross-Encoder 리랭커 활성화 여부 |
| `RERANKER_MODEL` | `BAAI/bge-reranker-v2-m3` | 2차 정밀 리랭커 모델 |
| `OMP_NUM_THREADS` | `4` | 4800U(8c/16t) CPU 스레드 수 |

---

## 3. 실행 및 중지 방법

### A. Windows (현재 PC) 네이티브 실행
```powershell
# 실행
.\deploy\start-windows.ps1

# 특정 Tailscale IP로 직접 바인딩 실행 시
.\deploy\start-windows.ps1 -BindHost 100.67.195.21 -Port 8765
```
- **중지:** 실행 중인 터미널에서 `Ctrl + C`.

### B. 4800U 64GB Linux 미니PC 이식 — Docker Compose (권장)
```bash
# 1. 프로젝트 복사 및 .env 작성
cp .env.example .env
# .env에서 BIND_HOST=127.0.0.1 (또는 미니PC의 Tailscale IP 100.x.y.z) 확인

# 2. 빌드 및 백그라운드 실행
docker compose -f deploy/docker-compose.yml up -d --build

# 3. 로그 확인 / 중지
docker compose -f deploy/docker-compose.yml logs -f
docker compose -f deploy/docker-compose.yml down
```

### C. 4800U Linux 네이티브(systemd) 실행
```bash
chmod +x deploy/start-linux.sh
sudo cp deploy/rag-notebook.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now rag-notebook
# 중지: sudo systemctl stop rag-notebook
```

---

## 4. Tailscale 사설망 전용 접속 (PC / 맥북 / 아이패드 Safari)

외부 공유기 포트포워딩이나 `0.0.0.0` 공개 바인딩 없이 2가지 방식으로 안전하게 접속합니다.

1. **권장 (`tailscale serve` HTTPS — 아이패드 Safari 최적화):**
   - `.env`에 `BIND_HOST=127.0.0.1`, `PORT=8765`로 서버를 실행한 뒤:
   ```bash
   tailscale serve --bg http://127.0.0.1:8765
   ```
   - 출력되는 `https://<호스트명>.<tailnet>.ts.net` 주소로 PC/맥북/아이패드 Safari에서 접속합니다. (HTTPS 자동 인증서 적용)
   - 해제 시: `tailscale serve --https=443 off`
2. **직접 Tailscale IP 바인딩:**
   - `.env`에 `BIND_HOST=<본인 Tailscale 100.x.y.z>` 설정 후 서버 실행 → `http://100.x.y.z:8765` 접속.
   - Windows 방화벽에서 Tailscale 인터페이스 인바운드 TCP `8765` 허용이 필요할 수 있습니다.

---

## 5. 내부 관리 도구 (CLI · MCP 서버 — 병합·크롭·일괄 인제스트·OCR 비교)

웹 UI는 학습(자료함 · 단권화/참고자료 열람 · 통합 Chat · 우측 출처 PDF)에만 집중하고, PDF 병합·300DPI 크롭·OCR 비교·일괄 인제스트는 CLI 및 MCP 서버로 제공합니다.

### A. CLI (`backend/cli.py`)
```powershell
# PDF 자동 분기 인제스트 (디지털=PyMuPDF 무료, 스캔=GLM-OCR)
.\backend\.venv\Scripts\python.exe backend\cli.py ingest .\sample\파일.pdf --title "문서명" --mode auto

# 등록된 문서 목록 조회
.\backend\.venv\Scripts\python.exe backend\cli.py list-docs

# 선택 페이지 무손실 PDF 병합 (북마크 포함)
.\backend\.venv\Scripts\python.exe backend\cli.py merge --title "단권화_병합본" --spec doc_xxxx:1-3,5 --spec doc_yyyy:2

# 정규화 bbox 300DPI PNG 크롭 추출
.\backend\.venv\Scripts\python.exe backend\cli.py crop doc_xxxx --page 1 --bbox 0.1,0.2,0.9,0.5 --label "핵심표"

# 샘플 5~10p OCR 비교
.\backend\.venv\Scripts\python.exe backend\cli.py ocr-benchmark doc_xxxx --start 1 --end 5 --providers glm_ocr
```

### B. MCP 서버 (`backend/mcp_server.py`, Stdio JSON-RPC 2.0)
에이전트/IDE MCP 설정에 아래와 같이 등록하면 `list_documents`, `search_materials`, `merge_pdf_pages`, `crop_pdf_region`, `run_ocr_benchmark`, `verify_python_code` 도구를 바로 호출할 수 있습니다.
```json
{
  "mcpServers": {
    "rag-notebook": {
      "command": "<PROJECT_ROOT>\\backend\\.venv\\Scripts\\python.exe",
      "args": ["<PROJECT_ROOT>\\backend\\mcp_server.py"]
    }
  }
}
```

## 6. OCR 엔진 비교 및 교체 방법

모든 OCR 엔진은 `backend/app/services/ingestion/base.py`의 `BaseOCRAdapter`를 구현해 동일한 스키마(`{doc_id, page, text, block_type, bbox}`)를 반환합니다.

1. **대량 파싱 전 샘플 5~10p 품질 검증:**
   - 스캔 PDF를 `parse_mode=force_pymupdf`로 먼저 올리거나 업로드 후 상단 **[OCR 비교]** 탭에서 5~10페이지를 지정하고 `glm_ocr` / `llamaparse` / `mistral_ocr`를 실행합니다.
   - 각 결과 카드의 **[우측 PDF에 bbox 오버레이 표시]**를 눌러 한국어 인식 텍스트와 `bbox` 박스 정렬을 눈으로 직접 비교합니다.
2. **최종 OCR 엔진 교체:**
   - `.env` 파일에서 단 1줄만 변경 후 서버를 재시작하면 됩니다:
     ```dotenv
     OCR_PROVIDER=glm_ocr      # 또는 llamaparse / mistral_ocr
     ```
   - 문서 업로드 시 UI 드롭다운에서도 문서별로 개별 엔진을 지정할 수 있습니다.

---

## 7. Google Drive 매일 자동 백업 (Linux · `rclone` + `systemd timer`)

실행 중인 SQLite WAL DB(`data/study.db`)를 안전하게 백업하기 위해 `sqlite3.backup()` 핫 스냅샷 + 무결성 검증(`PRAGMA integrity_check`) 후 `rclone`으로 증분 백업합니다.

### 1) `rclone` 설치 및 Google Drive 연결 (최초 1회)
```bash
sudo apt update && sudo apt install -y rclone
rclone config
# n (New remote) -> 이름: gdrive -> Storage: drive (Google Drive) -> 브라우저 OAuth 인증 완료
```

### 2) 수동 테스트 실행
```bash
python3 /opt/rag-notebook/deploy/backup_to_gdrive.py
# (원격 경로/보관일수 커스텀은 .env에 GDRIVE_RCLONE_REMOTE, BACKUP_RETENTION_DAYS 추가 가능)
```

### 3) 매일 새벽 3시 자동 실행 (`systemd timer` 등록)
```bash
# deploy/rag-notebook-backup.service 내 User 및 WorkingDirectory 확인 후:
sudo cp deploy/rag-notebook-backup.service deploy/rag-notebook-backup.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now rag-notebook-backup.timer

# 타이머 상태 및 최근 백업 로그 확인
systemctl list-timers rag-notebook-backup.timer
journalctl -u rag-notebook-backup.service -n 30 --no-pager
```

### 4) 장애/실수 시 복구 방법
```bash
sudo systemctl stop rag-notebook
rclone copyto gdrive:RAG-Notebook-Backup/latest/study.db /opt/rag-notebook/data/study.db
# 특정 날짜로 되돌리려면: daily/study_YYYY-MM-DD.db 지정
rclone sync gdrive:RAG-Notebook-Backup/pdfs /opt/rag-notebook/data/pdfs
rclone sync gdrive:RAG-Notebook-Backup/crops /opt/rag-notebook/data/crops
sudo systemctl start rag-notebook
```
