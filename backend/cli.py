"""
RAG-Notebook Internal CLI — PDF ingestion, lossless page merge, 300DPI bbox crop,
sample OCR benchmark, and hybrid search outside the study Web UI.

Examples:
  python cli.py ingest ../sample/foo.pdf --subject general --mode auto
  python cli.py list-docs
  python cli.py merge --title "단권화_병합" --spec doc_xxx:1-3,5 --spec doc_yyy:2
  python cli.py crop doc_xxx --page 1 --bbox 0.1,0.2,0.9,0.5 --label "핵심 표"
  python cli.py ocr-benchmark doc_xxx --start 1 --end 5 --providers glm_ocr
  python cli.py search "비고츠키 근접발달영역" --scope all
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import uuid
from pathlib import Path

import fitz

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import get_settings
from app.db import get_db, utc_now_iso
from app.models import MergePageSelection, SearchRequest
from app.services.ingestion.factory import get_ocr_adapter
from app.services.ingestion.pipeline import ingest_pdf_document
from app.services.pdf_ops import create_bbox_crop, merge_pdf_pages_lossless
from app.services.retrieval.hybrid import get_retriever


def _parse_pages(expr: str) -> list[int]:
    pages: list[int] = []
    for part in expr.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            pages.extend(range(int(a), int(b) + 1))
        else:
            pages.append(int(part))
    return pages


async def cmd_ingest(args: argparse.Namespace) -> None:
    pdf_src = Path(args.pdf).resolve()
    if not pdf_src.exists() or pdf_src.stat().st_size == 0:
        raise SystemExit(f"유효하지 않거나 빈 PDF 파일입니다: {pdf_src}")

    settings = get_settings()
    settings.ensure_dirs()
    db = get_db()

    content = pdf_src.read_bytes()
    file_hash = hashlib.sha256(content).hexdigest()
    existing = db.fetchone("SELECT doc_id, title, status FROM documents WHERE file_hash = ?", (file_hash,))
    if existing and not args.force:
        print(json.dumps({"skipped": True, "reason": "duplicate_hash", **existing}, ensure_ascii=False, indent=2))
        return

    doc_id = f"doc_{uuid.uuid4().hex[:12]}"
    dest_path = settings.pdfs_dir / f"{doc_id}.pdf"
    dest_path.write_bytes(content)

    with fitz.open(str(dest_path)) as doc:
        page_count = len(doc)

    title = args.title or pdf_src.stem
    folder_path = args.folder or "일반"
    tags_list = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
    ocr_engine = args.ocr or settings.ocr_provider
    db.execute(
        """
        INSERT INTO documents (
            doc_id, filename, title, subject, folder_path, tags_json,
            file_path, file_hash, file_size,
            page_count, status, ocr_engine, digital_pages, ocr_pages, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, 0, 0, ?)
        """,
        (
            doc_id,
            pdf_src.name,
            title,
            args.subject,
            folder_path,
            json.dumps(tags_list, ensure_ascii=False),
            str(dest_path),
            file_hash,
            len(content),
            page_count,
            ocr_engine,
            utc_now_iso(),
        ),
    )

    res = await ingest_pdf_document(
        doc_id=doc_id,
        pdf_path=dest_path,
        title=title,
        subject=args.subject,
        parse_mode=args.mode,
        ocr_provider=ocr_engine,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_list_docs(_: argparse.Namespace) -> None:
    db = get_db()
    rows = db.fetchall(
        "SELECT doc_id, title, subject, page_count, digital_pages, ocr_pages, status, ocr_engine FROM documents ORDER BY created_at DESC"
    )
    print(json.dumps(rows, ensure_ascii=False, indent=2))


def cmd_merge(args: argparse.Namespace) -> None:
    selections: list[MergePageSelection] = []
    for spec in args.spec:
        doc_id, page_expr = spec.split(":", 1)
        selections.append(MergePageSelection(doc_id=doc_id.strip(), pages=_parse_pages(page_expr)))
    res = merge_pdf_pages_lossless(args.title, selections)
    print(json.dumps(res.model_dump(), ensure_ascii=False, indent=2))


def cmd_crop(args: argparse.Namespace) -> None:
    bbox = [float(x.strip()) for x in args.bbox.split(",")]
    res = create_bbox_crop(
        doc_id=args.doc_id,
        page=args.page,
        bbox=bbox,
        label=args.label,
        dpi=args.dpi,
    )
    print(json.dumps(res.model_dump(), ensure_ascii=False, indent=2))


async def cmd_ocr_benchmark(args: argparse.Namespace) -> None:
    db = get_db()
    doc = db.fetchone("SELECT file_path, page_count FROM documents WHERE doc_id = ?", (args.doc_id,))
    if not doc:
        raise SystemExit(f"문서를 찾을 수 없습니다: {args.doc_id}")
    pages = list(range(args.start, min(args.end, int(doc["page_count"])) + 1))
    out = []
    for provider in args.providers:
        adapter = get_ocr_adapter(provider)
        blocks = await adapter.parse_pdf_pages(Path(doc["file_path"]), args.doc_id, pages)
        out.append(
            {
                "provider": provider,
                "pages": pages,
                "block_count": len(blocks),
                "bbox_coverage": round(
                    sum(1 for b in blocks if b.bbox) / max(1, len(blocks)), 3
                ),
                "sample_texts": [b.text[:120] for b in blocks[:5]],
            }
        )
    print(json.dumps(out, ensure_ascii=False, indent=2))


def cmd_search(args: argparse.Namespace) -> None:
    res = get_retriever().search(
        SearchRequest(query=args.query, scope=args.scope, top_k=args.top_k, use_reranker=not args.no_rerank)
    )
    print(json.dumps(res.model_dump(), ensure_ascii=False, indent=2))


def cmd_reindex(_args: argparse.Namespace) -> None:
    """Re-embed all existing PDF & Note chunks with the currently configured embedding backend."""
    from app.services.retrieval.embeddings import get_embedding_service

    db = get_db()
    settings = get_settings()
    rows = db.fetchall("SELECT chunk_id, heading_path, text FROM chunks ORDER BY rowid ASC")
    if not rows:
        print("재임베딩할 청크가 없습니다.")
        return

    embedder = get_embedding_service()
    texts = [
        f"{r['heading_path']}\n{r['text']}".strip() if r.get("heading_path") else r["text"]
        for r in rows
    ]
    print(
        f"Re-embedding {len(texts)} chunks using backend={settings.embedding_backend} "
        f"(doc_model={settings.voyage_document_embedding_model if settings.embedding_backend == 'voyage' else settings.embedding_model})..."
    )
    vecs = embedder.embed_texts(texts)
    dim = int(vecs.shape[1]) if vecs.ndim == 2 else 0
    with db.connection() as conn:
        for row, vec in zip(rows, vecs):
            conn.execute(
                "UPDATE chunks SET embedding = ?, embedding_dim = ? WHERE chunk_id = ?",
                (vec.astype("float32").tobytes(), dim, row["chunk_id"]),
            )
    print(json.dumps({"reindexed_chunks": len(rows), "embedding_dim": dim}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag-notebook-cli", description="RAG-Notebook 내부 관리/PDF 도구 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest", help="PDF 업로드 및 분기 파싱/인덱싱")
    p_ing.add_argument("pdf", help="PDF 파일 경로")
    p_ing.add_argument("--title", default="")
    p_ing.add_argument("--subject", default="general", choices=["cs", "pedagogy", "general"])
    p_ing.add_argument("--folder", default="일반")
    p_ing.add_argument("--tags", default="", help="쉼표 구분 태그 (예: 전공,컴퓨터구조,C)")
    p_ing.add_argument("--mode", default="auto", choices=["auto", "force_pymupdf", "force_ocr"])
    p_ing.add_argument("--ocr", default=None, choices=["glm_ocr", "llamaparse", "mistral_ocr"])
    p_ing.add_argument("--force", action="store_true")

    sub.add_parser("list-docs", help="등록된 PDF 목록 조회")

    p_mrg = sub.add_parser("merge", help="선택 페이지 무손실 PDF 병합")
    p_mrg.add_argument("--title", default="단권화_병합본")
    p_mrg.add_argument("--spec", action="append", required=True, help="doc_id:1-3,5 형식")

    p_crp = sub.add_parser("crop", help="정규화 bbox 고해상도 PNG 크롭")
    p_crp.add_argument("doc_id")
    p_crp.add_argument("--page", type=int, required=True)
    p_crp.add_argument("--bbox", required=True, help="x1,y1,x2,y2 (0..1)")
    p_crp.add_argument("--label", default="")
    p_crp.add_argument("--dpi", type=int, default=300)

    p_bmk = sub.add_parser("ocr-benchmark", help="샘플 페이지 OCR 비교")
    p_bmk.add_argument("doc_id")
    p_bmk.add_argument("--start", type=int, default=1)
    p_bmk.add_argument("--end", type=int, default=5)
    p_bmk.add_argument("--providers", nargs="+", default=["glm_ocr"])

    p_sch = sub.add_parser("search", help="하이브리드 RAG 검색")
    p_sch.add_argument("query")
    p_sch.add_argument("--scope", default="all", choices=["all", "pdf", "note"])
    p_sch.add_argument("--top-k", type=int, default=5)
    p_sch.add_argument("--no-rerank", action="store_true")

    sub.add_parser("reindex", help="현재 임베딩 모델로 기존 DB 청크 전체 재임베딩 (OCR/파싱 유지)")

    args = parser.parse_args()
    if args.command == "ingest":
        asyncio.run(cmd_ingest(args))
    elif args.command == "list-docs":
        cmd_list_docs(args)
    elif args.command == "merge":
        cmd_merge(args)
    elif args.command == "crop":
        cmd_crop(args)
    elif args.command == "ocr-benchmark":
        asyncio.run(cmd_ocr_benchmark(args))
    elif args.command == "search":
        cmd_search(args)
    elif args.command == "reindex":
        cmd_reindex(args)


if __name__ == "__main__":
    main()
