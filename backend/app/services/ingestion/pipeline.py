from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ...config import get_settings
from ...db import get_db, utc_now_iso
from ...models import OcrProviderType, ParseModeType, ParsedBlock
from ..retrieval.embeddings import get_embedding_service
from ..retrieval.tokenizer import tokenize_for_fts
from .chunker import build_note_chunks, build_pdf_chunks
from .classifier import classify_pdf_pages
from .factory import get_ocr_adapter
from .pymupdf_parser import parse_digital_pages_pymupdf

logger = logging.getLogger(__name__)


async def ingest_pdf_document(
    doc_id: str,
    pdf_path: Path,
    title: str,
    subject: str,
    parse_mode: ParseModeType = "auto",
    ocr_provider: OcrProviderType | None = None,
) -> dict[str, Any]:
    """
    Full PDF ingestion pipeline:
      1. Classify every page: clean digital -> local PyMuPDF; scanned/complex -> Cloud OCR adapter
      2. Save canonical ParsedBlocks (with normalized bbox) to SQLite
      3. Build layout-aware contextual chunks + Korean/technical FTS5 tokens + local embeddings
      4. Persist chunks & update document status
    """
    db = get_db()
    settings = get_settings()
    provider_name = ocr_provider or settings.ocr_provider

    db.execute(
        "UPDATE documents SET status = 'processing', ocr_engine = ?, error_message = NULL WHERE doc_id = ?",
        (provider_name, doc_id),
    )

    try:
        classifications = classify_pdf_pages(pdf_path, mode=parse_mode)
        digital_pages = [c.page for c in classifications if c.route == "digital"]
        ocr_pages = [c.page for c in classifications if c.route == "ocr"]

        all_blocks: list[ParsedBlock] = []
        if digital_pages:
            all_blocks.extend(parse_digital_pages_pymupdf(pdf_path, doc_id, digital_pages))

        if ocr_pages:
            adapter = get_ocr_adapter(provider_name)
            ocr_blocks = await adapter.parse_pdf_pages(pdf_path, doc_id, ocr_pages)
            all_blocks.extend(ocr_blocks)

        all_blocks.sort(key=lambda b: (b.page, b.bbox[1] if b.bbox else 0.0))

        # Persist blocks
        with db.connection() as conn:
            conn.execute("DELETE FROM blocks WHERE doc_id = ?", (doc_id,))
            for idx, blk in enumerate(all_blocks):
                bx1, by1, bx2, by2 = blk.bbox if blk.bbox and len(blk.bbox) == 4 else (None, None, None, None)
                conn.execute(
                    """
                    INSERT INTO blocks (
                        block_id, doc_id, page, block_index, block_type,
                        text, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                        parser_source, heading_path, confidence, raw_label
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        blk.block_id,
                        doc_id,
                        blk.page,
                        idx,
                        blk.block_type,
                        blk.text,
                        bx1,
                        by1,
                        bx2,
                        by2,
                        blk.parser_source,
                        blk.heading_path,
                        blk.confidence,
                        blk.raw_label,
                    ),
                )

        # Build chunks + FTS tokens + embeddings
        chunks = build_pdf_chunks(doc_id, title, subject, all_blocks)
        if chunks:
            embedder = get_embedding_service()
            vecs = embedder.embed_texts([c["text"] for c in chunks])
            now = utc_now_iso()
            for c, vec in zip(chunks, vecs):
                c["fts_tokens"] = tokenize_for_fts(c["text"])
                c["embedding"] = vec.tobytes()
                c["embedding_dim"] = int(vec.shape[0])
                c["created_at"] = now

        db.delete_source_chunks("pdf", doc_id)
        db.insert_chunks(chunks)

        db.execute(
            """
            UPDATE documents
            SET status = 'ready',
                page_count = ?,
                digital_pages = ?,
                ocr_pages = ?,
                ocr_engine = ?,
                error_message = NULL
            WHERE doc_id = ?
            """,
            (len(classifications), len(digital_pages), len(ocr_pages), provider_name, doc_id),
        )
        return {
            "doc_id": doc_id,
            "status": "ready",
            "page_count": len(classifications),
            "digital_pages": len(digital_pages),
            "ocr_pages": len(ocr_pages),
            "block_count": len(all_blocks),
            "chunk_count": len(chunks),
        }
    except Exception as exc:
        logger.exception("Ingestion failed for doc_id=%s", doc_id)
        db.execute(
            "UPDATE documents SET status = 'error', error_message = ? WHERE doc_id = ?",
            (str(exc)[:1000], doc_id),
        )
        raise


def reindex_study_note(
    note_id: str,
    title: str,
    folder_path: str,
    subject: str,
    content_json: dict[str, Any] | None,
    content_md: str,
    citations_map: dict[str, dict[str, Any]],
) -> int:
    """Incrementally re-index a Study Note (단권화 정리본) into the unified hybrid RAG index."""
    db = get_db()
    chunks = build_note_chunks(
        note_id=note_id,
        title=title,
        folder_path=folder_path,
        subject=subject,
        content_json=content_json,
        content_md=content_md,
        citations_map=citations_map,
    )
    if chunks:
        embedder = get_embedding_service()
        vecs = embedder.embed_texts([c["text"] for c in chunks])
        now = utc_now_iso()
        for c, vec in zip(chunks, vecs):
            c["fts_tokens"] = tokenize_for_fts(c["text"])
            c["embedding"] = vec.tobytes()
            c["embedding_dim"] = int(vec.shape[0])
            c["created_at"] = now

    db.delete_source_chunks("note", note_id)
    db.insert_chunks(chunks)
    return len(chunks)
