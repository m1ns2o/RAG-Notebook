"""
RAG-Notebook Stdio MCP Server (JSON-RPC 2.0 / Model Context Protocol).
Exposes internal PDF & RAG utilities (lossless merge, 300DPI bbox crop,
OCR benchmark, hybrid search, Python verification sandbox) to MCP clients/agents
without cluttering the main study Web UI.

Run:
  backend/.venv/Scripts/python.exe backend/mcp_server.py
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.db import get_db
from app.models import MergePageSelection, SearchRequest
from app.services.ingestion.factory import get_ocr_adapter
from app.services.pdf_ops import create_bbox_crop, merge_pdf_pages_lossless
from app.services.python_sandbox import run_python_verification
from app.services.retrieval.hybrid import get_retriever

TOOLS = [
    {
        "name": "list_documents",
        "description": "등록된 참고자료 PDF 문서 목록과 디지털/OCR 페이지 현황을 조회합니다.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "search_materials",
        "description": "참고자료 PDF와 단권화 노트를 하이브리드 RAG(BM25 + bge-m3 + 리랭커)로 탐색합니다.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "scope": {"type": "string", "enum": ["all", "pdf", "note"], "default": "all"},
                "top_k": {"type": "integer", "default": 6},
            },
            "required": ["query"],
        },
    },
    {
        "name": "merge_pdf_pages",
        "description": "선택한 원본 PDF 페이지들을 100% 무손실로 병합하고 목차(북마크)를 자동 삽입합니다.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "selections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "doc_id": {"type": "string"},
                            "pages": {"type": "array", "items": {"type": "integer"}},
                            "section_title": {"type": "string"},
                        },
                        "required": ["doc_id", "pages"],
                    },
                },
            },
            "required": ["title", "selections"],
        },
    },
    {
        "name": "crop_pdf_region",
        "description": "원본 PDF 페이지의 정규화 bbox([x1,y1,x2,y2], 0..1) 영역을 300DPI PNG로 크롭 추출합니다.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string"},
                "page": {"type": "integer"},
                "bbox": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
                "label": {"type": "string"},
                "dpi": {"type": "integer", "default": 300},
            },
            "required": ["doc_id", "page", "bbox"],
        },
    },
    {
        "name": "run_ocr_benchmark",
        "description": "샘플 스캔 PDF 페이지(최대 10p)에 대해 지정된 OCR 어댑터 품질 및 bbox 정밀도를 비교합니다.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string"},
                "page_start": {"type": "integer", "default": 1},
                "page_end": {"type": "integer", "default": 5},
                "providers": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["glm_ocr", "llamaparse", "mistral_ocr"]},
                    "default": ["glm_ocr"],
                },
            },
            "required": ["doc_id"],
        },
    },
    {
        "name": "verify_python_code",
        "description": "격리된 로컬 Python 샌드박스에서 CS 알고리즘/진법/서브넷 계산 코드를 실행 검증합니다.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
                "expected_answer": {"type": "string"},
            },
            "required": ["code"],
        },
    },
]


async def call_tool(name: str, args: dict[str, Any]) -> Any:
    if name == "list_documents":
        return get_db().fetchall(
            "SELECT doc_id, title, subject, page_count, digital_pages, ocr_pages, status FROM documents ORDER BY created_at DESC"
        )
    if name == "search_materials":
        res = get_retriever().search(
            SearchRequest(
                query=args["query"],
                scope=args.get("scope", "all"),
                top_k=int(args.get("top_k", 6)),
            )
        )
        return res.model_dump()
    if name == "merge_pdf_pages":
        sels = [MergePageSelection(**s) for s in args["selections"]]
        return merge_pdf_pages_lossless(args["title"], sels).model_dump()
    if name == "crop_pdf_region":
        return create_bbox_crop(
            doc_id=args["doc_id"],
            page=int(args["page"]),
            bbox=[float(v) for v in args["bbox"]],
            label=args.get("label", ""),
            dpi=int(args.get("dpi", 300)),
        ).model_dump()
    if name == "run_ocr_benchmark":
        db = get_db()
        doc = db.fetchone("SELECT file_path, page_count FROM documents WHERE doc_id = ?", (args["doc_id"],))
        if not doc:
            raise ValueError(f"문서를 찾을 수 없습니다: {args['doc_id']}")
        p1 = max(1, int(args.get("page_start", 1)))
        p2 = min(int(doc["page_count"]), int(args.get("page_end", p1 + 4)))
        pages = list(range(p1, min(p2, p1 + 9) + 1))
        results = []
        for prov in args.get("providers", ["glm_ocr"]):
            blocks = await get_ocr_adapter(prov).parse_pdf_pages(Path(doc["file_path"]), args["doc_id"], pages)
            results.append(
                {
                    "provider": prov,
                    "pages": pages,
                    "block_count": len(blocks),
                    "blocks": [b.model_dump() for b in blocks[:20]],
                }
            )
        return results
    if name == "verify_python_code":
        return run_python_verification(
            args["code"], expected_answer=args.get("expected_answer")
        ).model_dump()
    raise ValueError(f"Unknown tool: {name}")


async def handle_message(req: dict[str, Any]) -> dict[str, Any] | None:
    req_id = req.get("id")
    method = req.get("method", "")
    params = req.get("params") or {}

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "rag-notebook-mcp", "version": "0.1.0"},
                "capabilities": {"tools": {}},
            },
        }
    if method == "notifications/initialized":
        return None
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        try:
            data = await call_tool(params["name"], params.get("arguments") or {})
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}]
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"isError": True, "content": [{"type": "text", "text": str(exc)}]},
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


async def main() -> None:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except Exception:
            continue
        resp = await handle_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    asyncio.run(main())
