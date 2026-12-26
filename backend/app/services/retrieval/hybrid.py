from __future__ import annotations

import json
from typing import Any

import numpy as np

from ...config import get_settings
from ...db import get_db
from ...models import SearchHit, SearchRequest, SearchResponse
from .embeddings import get_embedding_service
from .reranker import get_reranker_service
from .tokenizer import build_fts5_match_query


class HybridRetriever:
    """
    2-Stage Dual-Corpus Hybrid Retriever (PDF Reference Docs + Study Notes):
      Stage 1: Dense Cosine (bge-m3) + BM25 (SQLite FTS5 + kiwipiepy) -> RRF (k=60)
      Stage 2: Cross-Encoder Rerank (bge-reranker-v2-m3 ONNX/CPU)
    """

    def _filter_sql(self, req: SearchRequest) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if req.scope == "pdf":
            clauses.append("source_kind = 'pdf'")
        elif req.scope == "note":
            clauses.append("source_kind = 'note'")

        if req.subject:
            clauses.append("subject = ?")
            params.append(req.subject)

        if req.doc_ids and req.note_ids:
            d_ph = ",".join("?" * len(req.doc_ids))
            n_ph = ",".join("?" * len(req.note_ids))
            clauses.append(
                f"((source_kind = 'pdf' AND doc_id IN ({d_ph})) OR (source_kind = 'note' AND note_id IN ({n_ph})))"
            )
            params.extend(req.doc_ids)
            params.extend(req.note_ids)
        elif req.doc_ids:
            d_ph = ",".join("?" * len(req.doc_ids))
            clauses.append(f"source_kind = 'pdf' AND doc_id IN ({d_ph})")
            params.extend(req.doc_ids)
        elif req.note_ids:
            n_ph = ",".join("?" * len(req.note_ids))
            clauses.append(f"source_kind = 'note' AND note_id IN ({n_ph})")
            params.extend(req.note_ids)

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        return where, params

    def search(self, req: SearchRequest) -> SearchResponse:
        if (
            req.doc_ids is not None
            and len(req.doc_ids) == 0
            and req.note_ids is not None
            and len(req.note_ids) == 0
        ):
            return SearchResponse(query=req.query, hits=[], used_reranker=False)
        db = get_db()
        settings = get_settings()
        where, params = self._filter_sql(req)

        rows = db.fetchall(
            f"""
            SELECT chunk_id, source_kind, source_id, doc_id, note_id,
                   title, subject, page, heading_path, text,
                   block_ids_json, primary_bbox_json, linked_citations_json,
                   embedding, embedding_dim
            FROM chunks
            {where}
            """,
            tuple(params),
        )
        if not rows:
            return SearchResponse(query=req.query, hits=[], used_reranker=False)

        row_map: dict[str, dict[str, Any]] = {r["chunk_id"]: r for r in rows}

        # 1A. Dense Cosine Search
        embedder = get_embedding_service()
        q_vec = embedder.embed_query(req.query)
        q_dim = int(q_vec.shape[0])

        dense_scores: dict[str, float] = {}
        valid_ids: list[str] = []
        vecs: list[np.ndarray] = []
        for r in rows:
            blob = r.get("embedding")
            dim = int(r.get("embedding_dim") or 0)
            if blob and dim == q_dim:
                valid_ids.append(r["chunk_id"])
                vecs.append(np.frombuffer(blob, dtype=np.float32))

        if vecs:
            mat = np.vstack(vecs)
            sims = mat @ q_vec
            for cid, score in zip(valid_ids, sims.tolist()):
                dense_scores[cid] = float(score)

        dense_ranked = sorted(dense_scores.items(), key=lambda kv: kv[1], reverse=True)
        dense_rank_map = {cid: idx + 1 for idx, (cid, _) in enumerate(dense_ranked)}

        # 1B. SQLite FTS5 BM25 Search (Korean morphemes + technical terms)
        bm25_scores: dict[str, float] = {}
        fts_query = build_fts5_match_query(req.query)
        if fts_query:
            try:
                fts_rows = db.fetchall(
                    """
                    SELECT chunk_id, bm25(chunks_fts, 1.8, 1.5, 1.0, 1.4) AS rank_score
                    FROM chunks_fts
                    WHERE chunks_fts MATCH ?
                    ORDER BY rank_score ASC
                    LIMIT 120
                    """,
                    (fts_query,),
                )
                for fr in fts_rows:
                    cid = fr["chunk_id"]
                    if cid in row_map:
                        # SQLite bm25() returns more negative for better matches
                        bm25_scores[cid] = float(-fr["rank_score"])
            except Exception:
                bm25_scores = {}

        bm25_ranked = sorted(bm25_scores.items(), key=lambda kv: kv[1], reverse=True)
        bm25_rank_map = {cid: idx + 1 for idx, (cid, _) in enumerate(bm25_ranked)}

        # 1C. Reciprocal Rank Fusion (RRF, k=60)
        k_rrf = 60.0
        candidate_ids = set(dense_rank_map.keys()) | set(bm25_rank_map.keys())
        if not candidate_ids:
            candidate_ids = set(row_map.keys())

        rrf_scores: dict[str, float] = {}
        for cid in candidate_ids:
            score = 0.0
            if cid in dense_rank_map:
                score += 1.0 / (k_rrf + dense_rank_map[cid])
            if cid in bm25_rank_map:
                score += 1.0 / (k_rrf + bm25_rank_map[cid])
            rrf_scores[cid] = score

        stage1_limit = max(req.top_k, settings.reranker_top_k_candidates)
        stage1_ids = [
            cid
            for cid, _ in sorted(
                rrf_scores.items(),
                key=lambda kv: (kv[1], dense_scores.get(kv[0], -1.0)),
                reverse=True,
            )[:stage1_limit]
        ]

        # 2. Optional Cross-Encoder Reranking
        rerank_map: dict[str, float] = {}
        used_reranker = False
        if req.use_reranker and settings.reranker_enabled and len(stage1_ids) > 1:
            reranker = get_reranker_service()
            passages = [row_map[cid]["text"] for cid in stage1_ids]
            scores = reranker.score_pairs(req.query, passages)
            if scores is not None and len(scores) == len(stage1_ids):
                used_reranker = True
                rerank_map = {cid: s for cid, s in zip(stage1_ids, scores)}
                stage1_ids.sort(
                    key=lambda cid: (rerank_map[cid], rrf_scores[cid]),
                    reverse=True,
                )

        if req.scope == "all":
            pdf_ids = [cid for cid in stage1_ids if row_map[cid]["source_kind"] == "pdf"]
            note_ids = [cid for cid in stage1_ids if row_map[cid]["source_kind"] == "note"]
            if not note_ids:
                note_ids = [
                    cid
                    for cid, _ in sorted(
                        rrf_scores.items(),
                        key=lambda kv: (kv[1], dense_scores.get(kv[0], -1.0)),
                        reverse=True,
                    )
                    if row_map[cid]["source_kind"] == "note"
                    and (bm25_scores.get(cid, 0.0) > 0.0 or dense_scores.get(cid, 0.0) >= 0.35)
                ][:3]
            if pdf_ids:
                # Reference PDFs keep FULL top_k slots; Study Notes are appended separately (<= 3) as auxiliary pointers
                final_ids = pdf_ids[: req.top_k] + note_ids[:3]
            else:
                final_ids = stage1_ids[: req.top_k]
        else:
            final_ids = stage1_ids[: req.top_k]
        hits: list[SearchHit] = []
        for cid in final_ids:
            r = row_map[cid]
            hits.append(
                SearchHit(
                    chunk_id=cid,
                    source_kind=r["source_kind"],
                    source_id=r["source_id"],
                    title=r["title"],
                    subject=r["subject"],
                    page=r["page"],
                    heading_path=r["heading_path"],
                    text=r["text"],
                    block_ids=json.loads(r["block_ids_json"] or "[]"),
                    bbox=json.loads(r["primary_bbox_json"]) if r["primary_bbox_json"] else None,
                    linked_citations=json.loads(r["linked_citations_json"] or "[]"),
                    dense_score=round(dense_scores.get(cid, 0.0), 5),
                    bm25_score=round(bm25_scores.get(cid, 0.0), 5),
                    rrf_score=round(rrf_scores.get(cid, 0.0), 6),
                    rerank_score=round(rerank_map[cid], 5) if cid in rerank_map else None,
                )
            )

        return SearchResponse(query=req.query, hits=hits, used_reranker=used_reranker)


_retriever_singleton: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    global _retriever_singleton
    if _retriever_singleton is None:
        _retriever_singleton = HybridRetriever()
    return _retriever_singleton
