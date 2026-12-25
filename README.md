# RAG-Notebook — 원본 출처 중심 임용 RAG 학습·단권화 웹 플랫폼

정보·컴퓨터 전공 및 교육학 임용시험 대비를 위한 **원본 출처 중심 RAG 학습·단권화 웹 플랫폼**입니다.  
Tailscale 사설망을 통해 PC·맥북·아이패드 브라우저에서 동작하며, 추후 아이패드 네이티브 `SwiftUI + PDFKit` 래퍼 연동을 지원합니다.

## 주요 기능
- **원본 PDF 출처 사이드뷰어 (`PDF.js`):**
  - 출처 칩(`[C1]`) 클릭 시 우측 패널 자동 오픈, 정확한 페이지 점프, `mix-blend-mode: multiply` 형광펜 `bbox` 하이라이트(텍스트 레이어/OCR 폴백 지원)
  - `폭맞춤`/`쪽맞춤` 자동 배율, 트랙패드 핀치(`Ctrl+휠`) PDF 내부 확대, 원클릭 `크게` 보기 오버레이(`Esc` 복귀), HTTP Range `206` + `ETag`/`304` + 모듈 LRU 캐시 + 아이패드 슬라이딩 캔버스 메모리 해제
  - 로컬 오프라인 한글 `CIDFont` CMap 및 표준 폰트 자동 번들링
- **유연한 워크스페이스 레이아웃:**
  - `자료함` / `문서(단권화·참고자료)` / `대화` / `출처 PDF` 전 패널 닫기·열기 및 **드래그 앤 드롭 순서 변경**(`localStorage` 자동 저장)
  - 폴더/태그 트리 구조 + NotebookLM 스타일 체크박스로 대화 탐색 범위 실시간 지정
- **2단계 하이브리드 RAG & 2모델 교차검증:**
  - `kiwipiepy` 한국어 형태소 BM25(FTS5) + `BAAI/bge-m3` + RRF + `BAAI/bge-reranker-v2-m3` 리랭커
  - 기본 초저가 모델 `DeepSeek V4.1 Flash (1214)` ↔ 이종 감수 모델 `GLM-5.3-Flash` 교차검증(OpenRouter `provider.sort: "price"` 고정, 다양한 이종 모델 선택 지원)
  - 원문 인용 대조 경고(`verified`/`partial`/`mismatch`) + 격리된 로컬 Python 실행 검증 샌드박스
- **단권화 노트 편집기 (`TipTap`) ↔ 원본 PDF 양방향 연동:**
  - 편집 후에도 출처 칩·크롭 카드 메타데이터(`doc_id`, `page`, `block_id`, `bbox`) 보존, 저장 시 RAG 자동 증분 인덱싱
- **디지털/스캔 자동 분기 파싱 & 내부 자동화 도구 (`CLI` / `MCP`):**
  - 텍스트 PDF는 로컬 `PyMuPDF` 무료 추출, 스캔·복합 페이지는 `GLM-OCR` (`LlamaParse` / `Mistral OCR` 교체 어댑터 포함) 자동 분기
  - PDF 무손실 병합, 300DPI `bbox` 크롭, OCR 비교 벤치마크는 [backend/cli.py](backend/cli.py) 및 [backend/mcp_server.py](backend/mcp_server.py)로 제공

## 빠른 시작
1. `.env.example`을 `.env`로 복사 후 API 키(`OPENROUTER_API_KEY`, `ZAI_API_KEY`) 입력
2. Windows 실행: `.\deploy\start-windows.ps1`
3. 4800U Linux Docker 실행: `docker compose -f deploy/docker-compose.yml up -d --build`

자세한 운영·Tailscale·OCR 교체 가이드는 [docs/OPERATIONS.md](docs/OPERATIONS.md), 아이패드 네이티브 브릿지 규격은 [docs/IPAD_NATIVE_BRIDGE.md](docs/IPAD_NATIVE_BRIDGE.md)를 참고하세요.
