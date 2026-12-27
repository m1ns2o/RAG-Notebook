from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .config import get_settings


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS folders (
    path TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tags (
    name TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    title TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT 'general',
    folder_path TEXT NOT NULL DEFAULT '일반',
    tags_json TEXT NOT NULL DEFAULT '[]',
    file_path TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    file_size INTEGER NOT NULL DEFAULT 0,
    page_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'pending',
    ocr_engine TEXT NOT NULL DEFAULT 'glm_ocr',
    digital_pages INTEGER NOT NULL DEFAULT 0,
    ocr_pages INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS blocks (
    block_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    page INTEGER NOT NULL,
    block_index INTEGER NOT NULL DEFAULT 0,
    block_type TEXT NOT NULL DEFAULT 'paragraph',
    text TEXT NOT NULL,
    bbox_x1 REAL,
    bbox_y1 REAL,
    bbox_x2 REAL,
    bbox_y2 REAL,
    parser_source TEXT NOT NULL DEFAULT 'pymupdf',
    heading_path TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 1.0,
    raw_label TEXT,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_blocks_doc_page ON blocks(doc_id, page, block_index);

CREATE TABLE IF NOT EXISTS notes (
    note_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    folder_path TEXT NOT NULL DEFAULT '일반',
    subject TEXT NOT NULL DEFAULT 'general',
    content_json TEXT NOT NULL,
    content_md TEXT NOT NULL DEFAULT '',
    citations_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    source_kind TEXT NOT NULL,           -- 'pdf' | 'note'
    source_id TEXT NOT NULL,             -- doc_id or note_id
    doc_id TEXT,
    note_id TEXT,
    title TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT 'general',
    page INTEGER,
    heading_path TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    fts_tokens TEXT NOT NULL DEFAULT '',
    block_ids_json TEXT NOT NULL DEFAULT '[]',
    primary_bbox_json TEXT,
    linked_citations_json TEXT NOT NULL DEFAULT '[]',
    embedding BLOB,
    embedding_dim INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_kind, source_id);
CREATE INDEX IF NOT EXISTS idx_chunks_subject ON chunks(subject);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    title,
    heading_path,
    text,
    fts_tokens,
    tokenize = 'unicode61 remove_diacritics 0'
);

CREATE TABLE IF NOT EXISTS crops (
    crop_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    page INTEGER NOT NULL,
    block_id TEXT,
    bbox_json TEXT NOT NULL,
    label TEXT NOT NULL DEFAULT '',
    image_path TEXT NOT NULL,
    width INTEGER NOT NULL DEFAULT 0,
    height INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_crops_doc_page ON crops(doc_id, page);

CREATE TABLE IF NOT EXISTS qa_sessions (
    session_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS qa_messages (
    message_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content_md TEXT NOT NULL,
    user_images_json TEXT NOT NULL DEFAULT '[]',
    user_attachments_json TEXT NOT NULL DEFAULT '[]',
    citations_json TEXT NOT NULL DEFAULT '[]',
    python_check_json TEXT,
    cross_check_json TEXT,
    note_action_json TEXT,
    retrieval_trace_json TEXT,
    usage_json TEXT,
    has_mismatch_warning INTEGER NOT NULL DEFAULT 0,
    model_used TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES qa_sessions(session_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chat_attachments (
    attachment_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    kind TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    file_size INTEGER NOT NULL DEFAULT 0,
    file_path TEXT NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 0,
    extracted_text TEXT NOT NULL DEFAULT '',
    preview_images_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_qa_messages_session ON qa_messages(session_id, created_at);

CREATE TABLE IF NOT EXISTS note_revisions (
    revision_id TEXT PRIMARY KEY,
    note_id TEXT NOT NULL,
    action_type TEXT NOT NULL DEFAULT 'append',
    summary TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    folder_path TEXT NOT NULL DEFAULT '단권화',
    subject TEXT NOT NULL DEFAULT 'general',
    content_json TEXT NOT NULL,
    content_md TEXT NOT NULL,
    citations_json TEXT NOT NULL DEFAULT '{}',
    created_new INTEGER NOT NULL DEFAULT 0,
    reverted_at TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_note_revisions_note ON note_revisions(note_id, created_at DESC);

CREATE TABLE IF NOT EXISTS ocr_benchmarks (
    benchmark_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    pages_json TEXT NOT NULL,
    results_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);
"""


class Database:
    def __init__(self, db_path: Path | None = None) -> None:
        settings = get_settings()
        settings.ensure_dirs()
        self.db_path = db_path or settings.db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            # Safe idempotent migrations for existing DBs
            qa_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(qa_messages)").fetchall()
            }
            if "cross_check_json" not in qa_cols:
                conn.execute("ALTER TABLE qa_messages ADD COLUMN cross_check_json TEXT")
            if "note_action_json" not in qa_cols:
                conn.execute("ALTER TABLE qa_messages ADD COLUMN note_action_json TEXT")
            if "retrieval_trace_json" not in qa_cols:
                conn.execute("ALTER TABLE qa_messages ADD COLUMN retrieval_trace_json TEXT")
            if "user_images_json" not in qa_cols:
                conn.execute("ALTER TABLE qa_messages ADD COLUMN user_images_json TEXT NOT NULL DEFAULT '[]'")
            if "user_attachments_json" not in qa_cols:
                conn.execute("ALTER TABLE qa_messages ADD COLUMN user_attachments_json TEXT NOT NULL DEFAULT '[]'")
            if "usage_json" not in qa_cols:
                conn.execute("ALTER TABLE qa_messages ADD COLUMN usage_json TEXT")

            doc_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(documents)").fetchall()
            }
            if "folder_path" not in doc_cols:
                conn.execute("ALTER TABLE documents ADD COLUMN folder_path TEXT NOT NULL DEFAULT '일반'")
            if "tags_json" not in doc_cols:
                conn.execute("ALTER TABLE documents ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]'")

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def fetchone(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(sql, params).fetchone()
            return dict(row) if row is not None else None

    def fetchall(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with self.connection() as conn:
            conn.execute(sql, params)

    def delete_source_chunks(self, source_kind: str, source_id: str) -> None:
        with self.connection() as conn:
            rows = conn.execute(
                "SELECT chunk_id FROM chunks WHERE source_kind = ? AND source_id = ?",
                (source_kind, source_id),
            ).fetchall()
            chunk_ids = [r["chunk_id"] for r in rows]
            for cid in chunk_ids:
                conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
            conn.execute(
                "DELETE FROM chunks WHERE source_kind = ? AND source_id = ?",
                (source_kind, source_id),
            )

    def insert_chunks(self, chunk_rows: list[dict[str, Any]]) -> None:
        if not chunk_rows:
            return
        now_fallback = utc_now_iso()
        chunk_params = [
            (
                c["chunk_id"],
                c["source_kind"],
                c["source_id"],
                c.get("doc_id"),
                c.get("note_id"),
                c["title"],
                c.get("subject", "general"),
                c.get("page"),
                c.get("heading_path", ""),
                c["text"],
                c.get("fts_tokens", ""),
                json.dumps(c.get("block_ids", []), ensure_ascii=False),
                json.dumps(c["primary_bbox"]) if c.get("primary_bbox") else None,
                json.dumps(c.get("linked_citations", []), ensure_ascii=False),
                c.get("embedding"),
                c.get("embedding_dim", 0),
                c.get("created_at", now_fallback),
            )
            for c in chunk_rows
        ]
        fts_del_params = [(c["chunk_id"],) for c in chunk_rows]
        fts_ins_params = [
            (
                c["chunk_id"],
                c["title"],
                c.get("heading_path", ""),
                c["text"],
                c.get("fts_tokens", ""),
            )
            for c in chunk_rows
        ]
        with self.connection() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO chunks (
                    chunk_id, source_kind, source_id, doc_id, note_id,
                    title, subject, page, heading_path, text, fts_tokens,
                    block_ids_json, primary_bbox_json, linked_citations_json,
                    embedding, embedding_dim, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                chunk_params,
            )
            conn.executemany("DELETE FROM chunks_fts WHERE chunk_id = ?", fts_del_params)
            conn.executemany(
                """
                INSERT INTO chunks_fts (chunk_id, title, heading_path, text, fts_tokens)
                VALUES (?, ?, ?, ?, ?)
                """,
                fts_ins_params,
            )


_db_singleton: Database | None = None


def get_db() -> Database:
    global _db_singleton
    if _db_singleton is None:
        _db_singleton = Database()
    return _db_singleton


def reset_db_singleton(db_path: Path | None = None) -> Database:
    global _db_singleton
    _db_singleton = Database(db_path=db_path)
    return _db_singleton
