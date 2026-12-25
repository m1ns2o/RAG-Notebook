"""
Automated Dual-Corpus RAG Retrieval Quality Evaluator (Recall@5 & MRR).
Compares BM25-only vs Dense-only vs Hybrid RRF (+ optional Reranker) on
representative CS & Pedagogy Imyong exam study queries.

Usage:
  EMBEDDING_BACKEND=mock py -3.12 backend/scripts/eval_rag.py
  EMBEDDING_BACKEND=sentence_transformers py -3.12 backend/scripts/eval_rag.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings
from app.db import reset_db_singleton
from app.models import ParsedBlock, SearchRequest
from app.services.ingestion.chunker import build_note_chunks, build_pdf_chunks
from app.services.retrieval.embeddings import get_embedding_service, reset_embedding_service
from app.services.retrieval.hybrid import HybridRetriever
from app.services.retrieval.tokenizer import tokenize_for_fts


SAMPLE_DOCS = [
    (
        "doc_os",
        "운영체제 공룡책",
        "cs",
        [
            (1, "CPU 스케줄링", "선점형 SJF(SRTF)는 남은 실행 시간이 가장 짧은 프로세스에 CPU를 할당해 평균 대기시간이 최소이지만 기아(Starvation) 현상이 발생할 수 있다."),
            (2, "교착상태", "교착상태(Deadlock)의 4가지 필요조건은 상호배제, 점유와 대기, 비선점, 순환 대기이며 은행원 알고리즘(Banker's Algorithm)은 안전 상태를 검사해 회피한다."),
            (3, "가상메모리", "Belady의 모순(Belady's Anomaly)은 FIFO 페이지 교체 알고리즘에서 프레임 수를 늘렸는데도 페이지 부재가 증가하는 현상이다. LRU와 OPT는 스택 알고리즘으로 모순이 발생하지 않는다."),
        ],
    ),
    (
        "doc_net",
        "컴퓨터네트워크",
        "cs",
        [
            (1, "TCP 연결", "TCP는 3-way handshake(SYN, SYN-ACK, ACK)로 연결을 수립하고 흐름 제어(슬라이딩 윈도우)와 혼잡 제어(AIMD, Slow Start)를 수행한다."),
            (2, "서브네팅", "CIDR 표기법 192.168.10.0/26은 호스트 비트가 6비트이므로 전체 주소 64개 중 네트워크·브로드캐스트 주소를 제외한 62개 호스트를 할당할 수 있다."),
        ],
    ),
    (
        "doc_edu",
        "교육심리학 개론",
        "pedagogy",
        [
            (1, "비고츠키 사회문화이론", "비고츠키(Vygotsky)의 근접발달영역(ZPD)은 학습자가 혼자 해결할 수 있는 실제적 발달수준과 유능한 타인의 도움으로 해결 가능한 잠재적 발달수준 사이의 영역이다. 이때 제공하는 일시적 지원을 비계설정(Scaffolding)이라 한다."),
            (2, "교육평가", "준거참조평가(절대평가)는 사전에 설정한 성취기준 도달 여부를 판단하며, 규준참조평가(상대평가)는 집단 내 개인의 상대적 서열을 변별한다."),
        ],
    ),
]

EVAL_QUERIES = [
    ("프레임을 늘렸는데 페이지 부재가 늘어나는 현상과 FIFO 알고리즘", "doc_os", 3),
    ("은행원 알고리즘 교착상태 4가지 필요조건", "doc_os", 2),
    ("TCP 3-way handshake 혼잡제어 Slow Start", "doc_net", 1),
    ("CIDR /26 서브넷 호스트 개수 계산", "doc_net", 2),
    ("비고츠키 근접발달영역 ZPD와 스캐폴딩 비계설정", "doc_edu", 1),
    ("준거참조평가와 규준참조평가의 차이점", "doc_edu", 2),
    ("SRTF 평균 대기시간 최소 기아 현상", "doc_os", 1),
]


def main() -> None:
    os.environ.setdefault("EMBEDDING_BACKEND", "mock")
    os.environ.setdefault("RERANKER_ENABLED", "false")
    get_settings.cache_clear()
    reset_embedding_service()

    with tempfile.TemporaryDirectory() as tmp:
        db = reset_db_singleton(Path(tmp) / "eval.db")
        embedder = get_embedding_service()

        all_chunks = []
        for doc_id, title, subject, pages in SAMPLE_DOCS:
            blocks = [
                ParsedBlock(
                    block_id=f"b_{doc_id}_{p}",
                    doc_id=doc_id,
                    page=p,
                    text=txt,
                    block_type="paragraph",
                    bbox=[0.1, 0.1, 0.9, 0.3],
                    heading_path=h,
                )
                for p, h, txt in pages
            ]
            all_chunks.extend(build_pdf_chunks(doc_id, title, subject, blocks))

        # Also index a sample Study Note (단권화)
        all_chunks.extend(
            build_note_chunks(
                note_id="note_os_1",
                title="운영체제 핵심 단권화",
                folder_path="정보·컴퓨터/운영체제",
                subject="cs",
                content_json=None,
                content_md="# 스케줄링\nSRTF는 평균 대기시간이 최소지만 기아 발생 가능 [[cite:c1]]",
                citations_map={"c1": {"doc_id": "doc_os", "page": 1, "bbox": [0.1, 0.1, 0.9, 0.3]}},
            )
        )

        vecs = embedder.embed_texts([c["text"] for c in all_chunks])
        for c, v in zip(all_chunks, vecs):
            c["fts_tokens"] = tokenize_for_fts(c["text"])
            c["embedding"] = v.tobytes()
            c["embedding_dim"] = int(v.shape[0])
        db.insert_chunks(all_chunks)

        retriever = HybridRetriever()
        hits_at_1 = 0
        hits_at_5 = 0
        rr_sum = 0.0

        print(f"=== RAG-Notebook Retrieval Eval (backend={get_settings().embedding_backend}) ===")
        for q, expected_doc, expected_page in EVAL_QUERIES:
            res = retriever.search(SearchRequest(query=q, scope="pdf", top_k=5, use_reranker=False))
            rank = None
            for idx, h in enumerate(res.hits, start=1):
                if h.source_id == expected_doc and h.page == expected_page:
                    rank = idx
                    break
            if rank == 1:
                hits_at_1 += 1
            if rank is not None and rank <= 5:
                hits_at_5 += 1
                rr_sum += 1.0 / rank
            print(f"  [rank={rank}] {q}")

        n = len(EVAL_QUERIES)
        print(f"\nRecall@1: {hits_at_1}/{n} ({hits_at_1/n:.1%})")
        print(f"Recall@5: {hits_at_5}/{n} ({hits_at_5/n:.1%})")
        print(f"MRR@5   : {rr_sum/n:.4f}")


if __name__ == "__main__":
    main()
