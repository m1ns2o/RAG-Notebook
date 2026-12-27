from __future__ import annotations

import re
import uuid
from typing import Any

from ...models import ParsedBlock
from .base import union_bboxes


ATOMIC_BLOCK_TYPES = {"table", "code", "formula", "figure"}
_MEANINGFUL_CHUNK_RE = re.compile(r"[A-Za-z0-9가-힣]")


def build_pdf_chunks(
    doc_id: str,
    title: str,
    subject: str,
    blocks: list[ParsedBlock],
    target_chars: int = 580,
    max_chars: int = 920,
) -> list[dict[str, Any]]:
    """
    Layout-aware semantic chunker:
    - Preserves heading_path contextual header on every chunk.
    - Never splits table / code / formula / figure blocks mid-block.
    - Tracks exact block_ids and union normalized bbox per chunk.
    """
    chunks: list[dict[str, Any]] = []
    if not blocks:
        return chunks

    sorted_blocks = sorted(blocks, key=lambda b: (b.page, b.bbox[1] if b.bbox else 0.0))

    buf_blocks: list[ParsedBlock] = []
    buf_len = 0
    current_heading = ""

    def flush() -> None:
        nonlocal buf_blocks, buf_len
        if not buf_blocks:
            return
        page = buf_blocks[0].page
        hpath = buf_blocks[0].heading_path or current_heading
        body = "\n".join(b.text.strip() for b in buf_blocks if b.text.strip())
        # Skip noise-only chunks (e.g., standalone `{`, `}`, stray page markers)
        has_figure = any(b.block_type == "figure" for b in buf_blocks)
        if not body or (not has_figure and len(_MEANINGFUL_CHUNK_RE.findall(body)) < 2):
            buf_blocks = []
            buf_len = 0
            return
        header = f"[{title}" + (f" | {hpath}" if hpath else "") + f" | p.{page}]"
        full_text = f"{header}\n{body}"
        chunks.append(
            {
                "chunk_id": f"chk_{doc_id[:8]}_{uuid.uuid4().hex[:10]}",
                "source_kind": "pdf",
                "source_id": doc_id,
                "doc_id": doc_id,
                "note_id": None,
                "title": title,
                "subject": subject,
                "page": page,
                "heading_path": hpath,
                "text": full_text,
                "block_ids": [b.block_id for b in buf_blocks],
                "primary_bbox": union_bboxes([b.bbox for b in buf_blocks if b.page == page]),
                "linked_citations": [],
            }
        )
        buf_blocks = []
        buf_len = 0

    for blk in sorted_blocks:
        txt = blk.text.strip()
        if not txt:
            continue
        if blk.heading_path:
            current_heading = blk.heading_path
        elif blk.block_type == "heading":
            current_heading = " ".join(txt.split())[:100]

        # Always flush on page change so every chunk maps cleanly to 1 exact page & bbox;
        # also flush on heading boundaries when buffer has content.
        if buf_blocks and buf_blocks[0].page != blk.page:
            flush()
        elif blk.block_type == "heading" and buf_len >= 120:
            flush()

        # Keep table / code / formula / figure intact as atomic chunk
        if blk.block_type in ATOMIC_BLOCK_TYPES:
            if buf_len >= 180:
                flush()
            buf_blocks.append(blk)
            buf_len += len(txt)
            flush()
            continue

        if buf_len + len(txt) > max_chars and buf_blocks:
            # Keep 1-block overlap if previous block is short paragraph for continuity
            prev_last = buf_blocks[-1]
            flush()
            if prev_last.block_type == "paragraph" and len(prev_last.text) <= 220 and prev_last.page == blk.page:
                buf_blocks.append(prev_last)
                buf_len += len(prev_last.text)

        buf_blocks.append(blk)
        buf_len += len(txt)

        if buf_len >= target_chars:
            flush()

    flush()
    return chunks


def _extract_tiptap_sections(
    content_json: dict[str, Any] | None,
    content_md: str,
    citations_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Parse TipTap ProseMirror JSON (or fallback Markdown) into heading-scoped sections,
    preserving linked PDF citation metadata referenced inside each section.
    """
    sections: list[dict[str, Any]] = []
    cur_heading = "본문"
    cur_lines: list[str] = []
    cur_cite_ids: list[str] = []

    def push_section() -> None:
        nonlocal cur_lines, cur_cite_ids
        text = "\n".join(line for line in cur_lines if line.strip()).strip()
        if not text:
            cur_lines = []
            cur_cite_ids = []
            return
        linked = []
        seen = set()
        for cid in cur_cite_ids:
            if cid in citations_map and cid not in seen:
                seen.add(cid)
                linked.append({"cite_id": cid, **citations_map[cid]})
        sections.append(
            {
                "heading": cur_heading,
                "text": text,
                "linked_citations": linked,
            }
        )
        cur_lines = []
        cur_cite_ids = []

    def walk_inline(node: dict[str, Any]) -> str:
        ntype = node.get("type", "")
        if ntype == "text":
            return str(node.get("text", ""))
        if ntype == "hardBreak":
            return "\n"
        if ntype == "citationChip":
            attrs = node.get("attrs") or {}
            cid = str(attrs.get("citeId") or "")
            label = str(attrs.get("label") or cid)
            if cid:
                cur_cite_ids.append(cid)
            return f" [{label}] "
        if ntype == "wikiLink":
            attrs = node.get("attrs") or {}
            return str(attrs.get("title") or attrs.get("target") or "")
        parts = [walk_inline(ch) for ch in node.get("content", []) if isinstance(ch, dict)]
        return "".join(parts)

    if isinstance(content_json, dict) and isinstance(content_json.get("content"), list):
        for block in content_json["content"]:
            if not isinstance(block, dict):
                continue
            btype = block.get("type", "")
            if btype == "heading":
                push_section()
                cur_heading = walk_inline(block).strip() or "제목 없음"
                cur_lines.append(f"## {cur_heading}")
            elif btype == "cropCard":
                attrs = block.get("attrs") or {}
                label = str(attrs.get("label") or "크롭 표/그림")
                cid = str(attrs.get("citeId") or "")
                if cid:
                    cur_cite_ids.append(cid)
                elif attrs.get("docId"):
                    cur_cite_ids.append(f"crop_{attrs.get('cropId', '')}")
                cur_lines.append(f"[크롭: {label}]")
            elif btype in ("bulletList", "orderedList"):
                for li in block.get("content", []):
                    if isinstance(li, dict):
                        cur_lines.append("- " + walk_inline(li).strip())
            elif btype == "codeBlock":
                cur_lines.append("```\n" + walk_inline(block) + "\n```")
            else:
                txt = walk_inline(block).strip()
                if txt:
                    cur_lines.append(txt)
        push_section()
        if sections:
            return sections

    # Fallback: parse Markdown string
    if content_md.strip():
        for line in content_md.splitlines():
            if line.lstrip().startswith("#"):
                push_section()
                cur_heading = line.lstrip("#").strip() or "본문"
                cur_lines.append(line)
            else:
                cur_lines.append(line)
        # Attach all note citations to fallback sections where referenced
        push_section()
        for sec in sections:
            for cid, meta in citations_map.items():
                if f"[[cite:{cid}]]" in sec["text"] or cid in sec["text"]:
                    sec["linked_citations"].append({"cite_id": cid, **meta})

    return sections


def build_note_chunks(
    note_id: str,
    title: str,
    folder_path: str,
    subject: str,
    content_json: dict[str, Any] | None,
    content_md: str,
    citations_map: dict[str, dict[str, Any]],
    max_chars: int = 850,
) -> list[dict[str, Any]]:
    """Convert a Study Note (단권화 정리본) into RAG chunks inheriting its linked PDF citations."""
    sections = _extract_tiptap_sections(content_json, content_md, citations_map)
    chunks: list[dict[str, Any]] = []

    for sec in sections:
        heading = sec["heading"]
        text = sec["text"]
        linked = sec["linked_citations"]
        hpath = f"{folder_path} > {title} > {heading}" if folder_path else f"{title} > {heading}"

        # Split overly long sections cleanly by paragraph
        parts: list[str] = []
        if len(text) <= max_chars:
            parts = [text]
        else:
            cur = ""
            for para in text.split("\n"):
                if len(cur) + len(para) + 1 > max_chars and cur:
                    parts.append(cur.strip())
                    cur = para
                else:
                    cur = (cur + "\n" + para).strip()
            if cur:
                parts.append(cur)

        for part in parts:
            full_text = f"[단권화 | {hpath}]\n{part}"
            primary_bbox = None
            primary_page = None
            if linked:
                first = linked[0]
                primary_bbox = first.get("bbox")
                primary_page = first.get("page")
            chunks.append(
                {
                    "chunk_id": f"nchk_{note_id[:8]}_{uuid.uuid4().hex[:10]}",
                    "source_kind": "note",
                    "source_id": note_id,
                    "doc_id": None,
                    "note_id": note_id,
                    "title": title,
                    "subject": subject,
                    "page": primary_page,
                    "heading_path": hpath,
                    "text": full_text,
                    "block_ids": [],
                    "primary_bbox": primary_bbox,
                    "linked_citations": linked,
                }
            )

    return chunks
