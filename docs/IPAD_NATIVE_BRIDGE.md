# Phase 2 아이패드 네이티브 앱 (`SwiftUI + WKWebView + PDFKit`) 연동 규격

RAG-Notebook 백엔드와 웹 프론트엔드는 추후 맥북 Xcode에서 **얇은 아이패드 네이티브 래퍼(~400줄 SwiftUI)**를 추가할 때 기존 코드를 수정하지 않고 즉시 연동되도록 API 및 JS 브릿지를 내장하고 있습니다.

## 1. 하이브리드 구조

- **좌측 패널 (`WKWebView`):** `https://<tailscale-host>/?viewer=native` 로드.
  - 웹앱(`frontend/src/lib/pdfBridge.ts`)이 `window.webkit.messageHandlers.pdfBridge`를 자동 감지해 웹 `PDF.js` 사이드탭을 숨기고 TipTap 단권화·Q&A·퀴즈 UI만 전체 폭으로 표시합니다.
- **우측 패널 (Apple 네이티브 `PDFKit` / `PDFView`):**
  - `GET /api/v1/documents/{doc_id}/file`에서 `ETag` / `X-File-SHA256`을 확인해 아이패드 로컬 캐시 디렉터리에 PDF를 1회 저장 후 `mmap` 기반 120Hz Metal 렌더링으로 즉시 엽니다.

## 2. Web → Native 메시지 규격 (`window.webkit.messageHandlers.pdfBridge`)

```json
{
  "action": "openCitation",
  "pdfUrl": "https://host.ts.net/api/v1/documents/doc_xxxx/file",
  "docId": "doc_xxxx",
  "docName": "운영체제_공룡책",
  "page": 142,
  "bbox": [0.12, 0.34, 0.88, 0.42],
  "quote": "선점형 SJF는 평균 대기시간이 최소이다.",
  "blockId": "pm_..."
}
```

### Swift `PDFKit` 좌표 변환 (좌상단 정규화 `[0..1]` → `PDFKit` 좌하단 포인트)

```swift
import PDFKit

func normalizedTopLeftToPDFKitRect(_ bbox: [Double], page: PDFPage) -> CGRect {
    let bounds = page.bounds(for: .mediaBox)
    let x1 = CGFloat(bbox[0]) * bounds.width
    let y1Top = CGFloat(bbox[1]) * bounds.height
    let x2 = CGFloat(bbox[2]) * bounds.width
    let y2Top = CGFloat(bbox[3]) * bounds.height
    return CGRect(
        x: bounds.minX + x1,
        y: bounds.maxY - y2Top,
        width: max(4, x2 - x1),
        height: max(4, y2Top - y1Top)
    )
}
```

## 3. Native → Web 역방향 인용/크롭 삽입 (`WKWebView.evaluateJavaScript`)

우측 네이티브 `PDFKit`에서 텍스트 선택 또는 영역 크롭 후 아래 JS를 호출하면 좌측 TipTap 에디터의 현재 커서 위치에 출처 칩 또는 300DPI 크롭 카드가 즉시 삽입됩니다.

```javascript
window.__ragNotebookNative.insertFromNativePdf({
  docId: "doc_xxxx",
  docName: "운영체제_공룡책",
  page: 142,
  bbox: [0.12, 0.34, 0.88, 0.42],
  quote: "선택된 원문 문장",
  blockId: null
});
```
