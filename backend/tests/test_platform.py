from __future__ import annotations

import io
import os
from pathlib import Path
from unittest.mock import AsyncMock, patch

import fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from app.config import get_settings
from app.db import reset_db_singleton
from app.main import create_app
from app.services.ingestion.classifier import classify_pdf_pages
from app.services.ingestion.glm_ocr import parse_glm_ocr_response, split_pdf_batches
from app.services.ingestion.llamaparse import parse_llamaparse_json
from app.services.ingestion.mistral_ocr import parse_mistral_ocr_response
from app.services.llm_client import OpenRouterClient
from app.services.python_sandbox import run_python_verification
from app.services.retrieval.embeddings import reset_embedding_service
from app.services.retrieval.reranker import reset_reranker_service
from app.services.verifier import verify_citations


def _make_digital_pdf(path: Path) -> None:
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((72, 90), "Chapter 1. CPU Scheduling & OS", fontsize=18)
    p1.insert_text(
        (72, 140),
        "Preemptive SJF (SRTF) minimizes average waiting time but may cause starvation.",
        fontsize=11,
    )
    p1.insert_text(
        (72, 180),
        "Banker's Algorithm avoids deadlock by checking safe state before resource allocation.",
        fontsize=11,
    )

    p2 = doc.new_page(width=595, height=842)
    p2.insert_text((72, 90), "Chapter 2. Vygotsky ZPD & TCP Handshake", fontsize=18)
    p2.insert_text(
        (72, 140),
        "TCP uses 3-way handshake (SYN, SYN-ACK, ACK) for reliable connection setup.",
        fontsize=11,
    )
    p2.insert_text(
        (72, 180),
        "CIDR 192.168.10.0/26 provides 62 usable host addresses and broadcast 192.168.10.63.",
        fontsize=11,
    )
    doc.save(str(path))
    doc.close()


def _make_scanned_pdf(path: Path, num_pages: int = 3) -> None:
    doc = fitz.open()
    for i in range(num_pages):
        img = Image.new("RGB", (600, 800), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([40, 40, 560, 760], outline=(0, 0, 0), width=3)
        draw.text((80, 120), f"Scanned Page {i + 1}", fill=(0, 0, 0))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        pg = doc.new_page(width=595, height=842)
        pg.insert_image(pg.rect, stream=buf.getvalue())
    doc.save(str(path))
    doc.close()


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("EMBEDDING_BACKEND", "mock")
    monkeypatch.setenv("RERANKER_ENABLED", "false")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("ZAI_API_KEY", "test-zai-key")
    get_settings.cache_clear()
    reset_embedding_service()
    reset_reranker_service()
    reset_db_singleton(tmp_path / "data" / "study.db")

    app = create_app()
    with TestClient(app) as tc:
        yield tc

    get_settings.cache_clear()


def test_classifier_digital_vs_scanned(tmp_path: Path):
    digital = tmp_path / "digital.pdf"
    scanned = tmp_path / "scanned.pdf"
    _make_digital_pdf(digital)
    _make_scanned_pdf(scanned, num_pages=2)

    d_cls = classify_pdf_pages(digital, mode="auto")
    s_cls = classify_pdf_pages(scanned, mode="auto")

    assert all(c.route == "digital" for c in d_cls)
    assert all(c.route == "ocr" for c in s_cls)


def test_ocr_adapters_normalization_and_batch_split(tmp_path: Path):
    scanned = tmp_path / "scanned5.pdf"
    _make_scanned_pdf(scanned, num_pages=5)

    # Verify batch splitting honors max_pages cap
    batches = split_pdf_batches(scanned, [1, 2, 3, 4, 5], max_pages=2, max_mb=45)
    assert [pages for pages, _ in batches] == [[1, 2], [3, 4], [5]]

    # GLM-OCR nested layout_details (0..1000 scale)
    glm_blocks = parse_glm_ocr_response(
        {
            "layout_details": [
                [
                    {"label": "title", "content": "운영체제 개요", "bbox_2d": [100, 50, 900, 120]},
                    {"label": "table", "content": "|A|B|\n|---|---|\n|1|2|", "bbox_2d": [100, 200, 900, 500]},
                ]
            ]
        },
        doc_id="doc_test1234",
        batch_page_map=[7],
    )
    assert len(glm_blocks) == 2
    assert glm_blocks[0].page == 7
    assert glm_blocks[0].block_type == "heading"
    assert glm_blocks[0].bbox == [0.1, 0.05, 0.9, 0.12]
    assert glm_blocks[1].block_type == "table"

    # LlamaParse normalization (x, y, w, h)
    lp_blocks = parse_llamaparse_json(
        {
            "pages": [
                {
                    "width": 1000,
                    "height": 2000,
                    "items": [
                        {"type": "heading", "md": "# 비고츠키", "bBox": {"x": 100, "y": 200, "w": 400, "h": 100}}
                    ],
                }
            ]
        },
        doc_id="doc_test1234",
        page_map=[3],
    )
    assert len(lp_blocks) == 1
    assert lp_blocks[0].page == 3
    assert lp_blocks[0].bbox == [0.1, 0.1, 0.5, 0.15]

    # Mistral OCR normalization
    mis_blocks = parse_mistral_ocr_response(
        {
            "pages": [
                {
                    "dimensions": {"width": 1000, "height": 1000},
                    "elements": [
                        {"type": "paragraph", "content": "근접발달영역 설명", "bbox": [50, 100, 950, 250]}
                    ],
                }
            ]
        },
        doc_id="doc_test1234",
        page_map=[4],
    )
    assert len(mis_blocks) == 1
    assert mis_blocks[0].bbox == [0.05, 0.1, 0.95, 0.25]


def test_openrouter_price_sort_locked(client: TestClient):
    llm = OpenRouterClient()
    payload = llm.build_payload([{"role": "user", "content": "hi"}])
    assert payload["model"].startswith("deepseek/deepseek-v4.1-flash")
    assert payload["provider"]["sort"] == "price"


def test_python_sandbox_safe_and_blocked():
    ok = run_python_verification(
        'import ipaddress\nnet = ipaddress.ip_network("192.168.10.0/26")\nprint(net.num_addresses - 2)',
        expected_answer="62",
    )
    assert ok.executed is True
    assert ok.exit_code == 0
    assert ok.stdout == "62"
    assert ok.matches_expected is True

    mismatch = run_python_verification("print(2 + 2)", expected_answer="5")
    assert mismatch.matches_expected is False

    blocked_os = run_python_verification("import os\nprint(os.listdir('.'))")
    assert blocked_os.executed is False
    assert blocked_os.blocked_reason is not None

    blocked_open = run_python_verification("open('x.txt', 'w').write('bad')")
    assert blocked_open.executed is False
    assert blocked_open.blocked_reason is not None


def test_e2e_upload_range_search_notes_verify_merge_crop(client: TestClient, tmp_path: Path):
    pdf_path = tmp_path / "cs_sample.pdf"
    _make_digital_pdf(pdf_path)

    # 1. Upload digital PDF (sync) with folder & tags -> PyMuPDF free extraction with bboxes
    with open(pdf_path, "rb") as f:
        up = client.post(
            "/api/v1/documents/upload",
            files={"file": ("cs_sample.pdf", f, "application/pdf")},
            data={
                "title": "CS 핵심교재",
                "subject": "cs",
                "folder_path": "전공/컴퓨터구조",
                "tags": "전공,컴퓨터구조,C,Python",
                "parse_mode": "auto",
                "run_sync": "true",
            },
        )
    assert up.status_code == 200
    doc = up.json()
    doc_id = doc["doc_id"]
    assert doc["status"] == "ready"
    assert doc["folder_path"] == "전공/컴퓨터구조"
    assert set(doc["tags"]) == {"전공", "컴퓨터구조", "C", "Python"}
    assert doc["digital_pages"] == 2
    assert doc["ocr_pages"] == 0

    # Verify PATCH metadata update (folder/tags) & Taxonomy CRUD
    patched = client.patch(
        f"/api/v1/documents/{doc_id}",
        json={"folder_path": "전공/운영체제", "tags": ["전공", "운영체제", "Python"]},
    )
    assert patched.status_code == 200
    assert patched.json()["folder_path"] == "전공/운영체제"
    assert "운영체제" in patched.json()["tags"]

    assert client.post("/api/v1/taxonomy/folders", json={"path": "전공/컴퓨터구조"}).status_code == 200
    assert client.post("/api/v1/taxonomy/tags", json={"name": "C"}).status_code == 200
    tax = client.get("/api/v1/taxonomy").json()
    assert "전공/컴퓨터구조" in tax["folders"]
    assert "C" in tax["tags"]
    assert client.request("DELETE", "/api/v1/taxonomy/folders", json={"path": "전공/컴퓨터구조"}).status_code == 200
    assert client.delete("/api/v1/taxonomy/tags/C").status_code == 200

    # Verify empty checkbox selection (doc_ids=[], note_ids=[]) returns 0 hits
    s_empty = client.post("/api/v1/search", json={"query": "SRTF", "scope": "all", "doc_ids": [], "note_ids": []})
    assert s_empty.status_code == 200
    assert s_empty.json()["hits"] == []

    # 2. Verify blocks have valid normalized [0..1] bboxes
    blocks = client.get(f"/api/v1/documents/{doc_id}/blocks?page=1").json()
    assert len(blocks) >= 2
    for b in blocks:
        assert b["bbox"] is not None
        assert 0.0 <= b["bbox"][0] < b["bbox"][2] <= 1.0
        assert 0.0 <= b["bbox"][1] < b["bbox"][3] <= 1.0

    # 3. Verify HTTP HEAD + Range 206 + ETag + 304 + X-File-SHA256 + .mjs MIME registration
    import mimetypes

    mjs_mime, _ = mimetypes.guess_type("pdf.worker.min-test.mjs")
    assert mjs_mime in ("application/javascript", "text/javascript")

    r_head = client.head(f"/api/v1/documents/{doc_id}/file")
    assert r_head.status_code == 200
    assert r_head.headers["accept-ranges"] == "bytes"
    assert int(r_head.headers["content-length"]) > 0

    r206 = client.get(f"/api/v1/documents/{doc_id}/file", headers={"Range": "bytes=0-127"})
    assert r206.status_code == 206
    assert r206.headers["accept-ranges"] == "bytes"
    assert r206.headers["content-range"].startswith("bytes 0-127/")
    assert len(r206.content) == 128
    etag = r206.headers["etag"]
    assert r206.headers["x-file-sha256"] == doc["file_hash"]

    r304 = client.get(f"/api/v1/documents/{doc_id}/file", headers={"If-None-Match": etag})
    assert r304.status_code == 304

    # 4. Citation Verification Harness (verified vs mismatch)
    target_block = next(b for b in blocks if "SRTF" in b["text"])
    verified_refs, has_mm, mm_cnt = verify_citations(
        [
            {
                "cite_id": "C1",
                "source_kind": "pdf",
                "block_id": target_block["block_id"],
                "quote": "Preemptive SJF (SRTF) minimizes average waiting time",
            },
            {
                "cite_id": "C2",
                "source_kind": "pdf",
                "block_id": target_block["block_id"],
                "quote": "Completely hallucinated unrelated sentence about quantum bananas",
            },
            {
                "cite_id": "C3",
                "source_kind": "pdf",
                "block_id": "nonexistent_blk",
                "quote": "Fake block",
            },
        ]
    )
    assert verified_refs[0].verification_status == "verified"
    assert verified_refs[0].bbox == target_block["bbox"]
    assert verified_refs[1].verification_status == "mismatch"
    assert verified_refs[2].verification_status == "mismatch"
    assert has_mm is True and mm_cnt == 2

    # 5. Study Note CRUD preserving citation metadata on edits + unified RAG search (scope='note' & 'all')
    note_create = client.post(
        "/api/v1/notes",
        json={
            "title": "운영체제 단권화",
            "folder_path": "정보·컴퓨터/운영체제",
            "subject": "cs",
            "content_md": "# CPU 스케줄링\nSRTF는 평균 대기시간이 최소이지만 기아 현상이 발생한다.",
            "citations_map": {
                "c_1": {
                    "source_kind": "pdf",
                    "doc_id": doc_id,
                    "doc_name": "CS 핵심교재",
                    "page": 1,
                    "block_id": target_block["block_id"],
                    "bbox": target_block["bbox"],
                    "quote": "Preemptive SJF (SRTF) minimizes average waiting time",
                }
            },
        },
    )
    assert note_create.status_code == 200
    note_id = note_create.json()["note_id"]

    # Edit note text without resending citations_map -> metadata MUST be preserved!
    note_upd = client.put(
        f"/api/v1/notes/{note_id}",
        json={"content_md": "# CPU 스케줄링\n편집한 문장: 기아 현상 해결을 위해 에이징(Aging)을 적용한다."},
    )
    assert note_upd.status_code == 200
    assert "c_1" in note_upd.json()["citations_map"]
    assert note_upd.json()["citations_map"]["c_1"]["bbox"] == target_block["bbox"]

    # Search scoped to 'note' finds edited study note
    s_note = client.post("/api/v1/search", json={"query": "에이징 Aging 기아", "scope": "note"})
    assert s_note.status_code == 200
    assert len(s_note.json()["hits"]) >= 1
    assert s_note.json()["hits"][0]["source_kind"] == "note"

    # Search scoped to 'pdf' finds original PDF block with bbox
    s_pdf = client.post("/api/v1/search", json={"query": "3-way handshake SYN-ACK", "scope": "pdf"})
    assert s_pdf.status_code == 200
    assert s_pdf.json()["hits"][0]["page"] == 2
    assert s_pdf.json()["hits"][0]["bbox"] is not None

    # 6. Mocked Q&A endpoint (structured citation + auto Python check + 2-model cross-verification)
    mock_qa_out = (
        {
            "answer_md": "CIDR /26은 62개 호스트를 지원합니다 [C1].",
            "citations": [
                {
                    "cite_id": "C1",
                    "source_kind": "pdf",
                    "block_id": target_block["block_id"],
                    "quote": "Preemptive SJF (SRTF) minimizes average waiting time",
                }
            ],
            "python_check_code": "import ipaddress\nprint(ipaddress.ip_network('192.168.10.0/26').num_addresses - 2)",
            "expected_answer": "62",
        },
        "deepseek/deepseek-v4.1-flash",
    )
    mock_audit_conflict = (
        {
            "verdict": "conflict",
            "summary": "인용된 블록은 SRTF 설명이며 /26 서브넷 근거는 p.2에 있습니다.",
            "issues": [
                {
                    "severity": "high",
                    "category": "unsupported_claim",
                    "detail": "인용 C1은 스케줄링 블록을 가리킵니다.",
                    "suggestion": "p.2 CIDR 블록을 인용하세요.",
                }
            ],
            "corrected_points": ["CIDR /26은 호스트 62개이며 p.2를 근거로 확인하세요."],
        },
        "z-ai/glm-5.3-flash",
    )
    with patch(
        "app.services.llm_client.OpenRouterClient.chat_json",
        new=AsyncMock(side_effect=[mock_qa_out, mock_audit_conflict]),
    ):
        qa = client.post(
            "/api/v1/study/qa",
            json={
                "question": "SRTF와 /26 서브넷 호스트 수?",
                "scope": "all",
                "rag_mode": "standard",
                "enable_cross_check": True,
                "auditor_model": "z-ai/glm-5.3-flash",
            },
        )
    assert qa.status_code == 200
    qa_data = qa.json()
    assert qa_data["has_mismatch_warning"] is False
    assert qa_data["citations"][0]["verification_status"] == "verified"
    assert qa_data["python_check"]["matches_expected"] is True
    assert qa_data["cross_check"]["executed"] is True
    assert qa_data["cross_check"]["auditor_model"] == "z-ai/glm-5.3-flash"
    assert qa_data["cross_check"]["verdict"] == "conflict"
    assert len(qa_data["cross_check"]["issues"]) == 1

    # Also verify standalone re-audit endpoint (/api/v1/study/cross-verify) with Gemini 3.7 Flash
    mock_audit_pass = (
        {
            "verdict": "pass",
            "summary": "원문 및 계산 결과와 정확히 일치합니다.",
            "issues": [],
            "corrected_points": [],
        },
        "google/gemini-3.7-flash",
    )
    with patch(
        "app.services.llm_client.OpenRouterClient.chat_json",
        new=AsyncMock(return_value=mock_audit_pass),
    ):
        re_audit = client.post(
            "/api/v1/study/cross-verify",
            json={
                "question": "SRTF 특징?",
                "answer_md": "SRTF는 평균 대기시간이 최소이나 기아 가능.",
                "citations": qa_data["citations"],
                "auditor_model": "google/gemini-3.7-flash",
            },
        )
    assert re_audit.status_code == 200
    assert re_audit.json()["verdict"] == "pass"
    assert re_audit.json()["auditor_model"] == "google/gemini-3.7-flash"

    # 7. Lossless PDF page merge + TOC bookmark check
    mrg = client.post(
        "/api/v1/pdf-tools/merge",
        json={
            "title": "단권화_테스트",
            "selections": [{"doc_id": doc_id, "pages": [2, 1], "section_title": "역순 병합"}],
        },
    )
    assert mrg.status_code == 200
    mrg_data = mrg.json()
    assert mrg_data["total_pages"] == 2
    dl = client.get(mrg_data["download_url"])
    assert dl.status_code == 200
    with fitz.open(stream=dl.content, filetype="pdf") as merged_pdf:
        assert len(merged_pdf) == 2
        # Verify vector text is still losslessly selectable on page 1 (original page 2)
        assert "3-way handshake" in merged_pdf[0].get_text("text")
        assert len(merged_pdf.get_toc()) >= 1

    # 8. High-res 300DPI bbox crop extraction
    cr = client.post(
        "/api/v1/pdf-tools/crops",
        json={
            "doc_id": doc_id,
            "page": 1,
            "bbox": target_block["bbox"],
            "block_id": target_block["block_id"],
            "label": "SRTF 핵심 문단",
            "dpi": 300,
        },
    )
    assert cr.status_code == 200
    crop_data = cr.json()
    assert crop_data["width"] > 100 and crop_data["height"] > 20
    img_resp = client.get(crop_data["image_url"])
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"


def test_voyage_asymmetric_embedding_and_rerank(monkeypatch: pytest.MonkeyPatch):
    from app.services.retrieval.embeddings import get_embedding_service
    from app.services.retrieval.reranker import get_reranker_service

    monkeypatch.setenv("EMBEDDING_BACKEND", "voyage")
    monkeypatch.setenv("RERANKER_BACKEND", "voyage")
    monkeypatch.setenv("RERANKER_ENABLED", "true")
    monkeypatch.setenv("VOYAGE_API_KEY", "pa-test-voyage-key")
    monkeypatch.setenv("VOYAGE_DOCUMENT_EMBEDDING_MODEL", "voyage-4-large")
    monkeypatch.setenv("VOYAGE_QUERY_EMBEDDING_MODEL", "voyage-4-lite")
    monkeypatch.setenv("VOYAGE_EMBEDDING_DIMENSION", "4")
    monkeypatch.setenv("VOYAGE_RERANK_MODEL", "rerank-3")
    get_settings.cache_clear()
    reset_embedding_service()
    reset_reranker_service()

    captured_embed_calls: list[dict] = []

    def fake_post(self, url, headers, payload, timeout):
        captured_embed_calls.append({"url": url, "payload": payload})
        return {
            "data": [
                {"index": i, "embedding": [3.0, 4.0, 0.0, 0.0]}
                for i in range(len(payload["input"]))
            ]
        }

    with patch("app.services.retrieval.embeddings.EmbeddingService._post_with_retry", new=fake_post):
        emb = get_embedding_service()
        doc_vecs = emb.embed_texts(["문서 청크 A", "문서 청크 B"])
        q_vec = emb.embed_query("검색 질문")

    assert doc_vecs.shape == (2, 4)
    assert q_vec.shape == (4,)
    # Verify L2 normalization ([3, 4, 0, 0] -> [0.6, 0.8, 0, 0])
    assert abs(float(doc_vecs[0][0]) - 0.6) < 1e-5
    assert captured_embed_calls[0]["payload"]["model"] == "voyage-4-large"
    assert captured_embed_calls[0]["payload"]["input_type"] == "document"
    assert captured_embed_calls[1]["payload"]["model"] == "voyage-4-lite"
    assert captured_embed_calls[1]["payload"]["input_type"] == "query"

    # Verify Voyage rerank-3 score mapping preserves original passage indices
    class FakeResp:
        status_code = 200
        text = "ok"

        def json(self):
            return {
                "data": [
                    {"index": 1, "relevance_score": 0.94},
                    {"index": 0, "relevance_score": 0.31},
                ]
            }

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, headers=None, json=None):
            assert url.endswith("/rerank")
            assert json["model"] == "rerank-3"
            return FakeResp()

    with patch("app.services.retrieval.reranker.httpx.Client", new=FakeClient):
        rr = get_reranker_service()
        scores = rr.score_pairs("SRTF 특징", ["관련 적은 문단", "SRTF 핵심 문단"])

    assert scores == [0.31, 0.94]

    get_settings.cache_clear()
    reset_embedding_service()
    reset_reranker_service()


def test_session_crud_and_sse_streaming_qa(client: TestClient, tmp_path: Path):
    pdf_path = tmp_path / "stream_sample.pdf"
    _make_digital_pdf(pdf_path)

    with open(pdf_path, "rb") as f:
        up = client.post(
            "/api/v1/documents/upload",
            files={"file": ("stream_sample.pdf", f, "application/pdf")},
            data={"title": "스트리밍 테스트 교재", "parse_mode": "auto", "run_sync": "true"},
        )
    assert up.status_code == 200
    doc_id = up.json()["doc_id"]
    blocks = client.get(f"/api/v1/documents/{doc_id}/blocks?page=1").json()
    target_block = next(b for b in blocks if "SRTF" in b["text"])

    async def fake_stream_text(self, **kwargs):
        yield {"type": "delta", "text": "SRTF는 평균 대기시간이 최소입니다 [C1].\n"}
        yield {
            "type": "delta",
            "text": (
                "<<<CITATIONS_JSON>>>\n"
                + '{"citations":[{"cite_id":"C1","source_kind":"pdf","block_id":"'
                + target_block["block_id"]
                + '","quote":"Preemptive SJF (SRTF) minimizes average waiting time"}],'
                + '"python_check_code":"","expected_answer":""}'
            ),
        }
        yield {"type": "done", "model_used": "deepseek/deepseek-v4.1-flash-1214"}

    mock_audit = (
        {
            "verdict": "pass",
            "confidence": 0.95,
            "summary": "정확함",
            "issues": [],
            "suggested_fix": "",
        },
        "z-ai/glm-5.3-flash",
    )

    with (
        patch("app.services.llm_client.OpenRouterClient.stream_text", new=fake_stream_text),
        patch("app.services.llm_client.OpenRouterClient.chat_json", new=AsyncMock(return_value=mock_audit)),
    ):
        resp = client.post(
            "/api/v1/study/qa/stream",
            json={
                "question": "SRTF 특징 알려줘",
                "scope": "all",
                "rag_mode": "standard",
                "enable_cross_check": True,
                "auditor_model": "z-ai/glm-5.3-flash",
                "use_reranker": False,
            },
        )

    assert resp.status_code == 200
    body = resp.text
    assert "event: delta" in body
    assert "event: answer_done" in body
    assert "event: cross_check" in body
    assert "event: done" in body

    sessions = client.get("/api/v1/study/sessions").json()
    assert len(sessions) == 1
    sid = sessions[0]["session_id"]
    assert sessions[0]["message_count"] == 2

    renamed = client.patch(f"/api/v1/study/sessions/{sid}", json={"title": "운영체제 SRTF 정리"})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "운영체제 SRTF 정리"

    deleted = client.delete(f"/api/v1/study/sessions/{sid}")
    assert deleted.status_code == 200
    assert client.get("/api/v1/study/sessions").json() == []


def test_chat_note_action_and_image_extraction(client: TestClient, tmp_path: Path):
    import io
    import json as jsonlib
    from PIL import Image
    from app.services.pdf_ops import extract_embedded_pdf_images

    # 1. Create a PDF with digital text + a real embedded raster figure on page 1
    pdf_path = tmp_path / "embedded_figure.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(
        (50, 70),
        "Chapter 4. Operating System Memory Management\n"
        "Paging eliminates external fragmentation using fixed-size frames and page tables.",
        fontsize=12,
    )
    img = Image.new("RGB", (240, 140), color=(40, 120, 90))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    page.insert_image(fitz.Rect(60, 150, 300, 290), stream=buf.getvalue())
    doc.save(str(pdf_path))
    doc.close()

    with open(pdf_path, "rb") as f:
        up = client.post(
            "/api/v1/documents/upload",
            files={"file": ("embedded_figure.pdf", f, "application/pdf")},
            data={"title": "운영체제 메모리 관리", "parse_mode": "auto", "run_sync": "true"},
        )
    assert up.status_code == 200
    doc_id = up.json()["doc_id"]
    blocks = client.get(f"/api/v1/documents/{doc_id}/blocks?page=1").json()
    target_block = next(b for b in blocks if "Paging" in b["text"])

    # 2. Verify raw embedded image extraction directly
    extracted = extract_embedded_pdf_images(doc_id=doc_id, page=1, max_images=2, label_prefix="메모리 도식")
    assert len(extracted) == 1
    assert extracted[0].width == 240 and extracted[0].height == 140
    assert len(extracted[0].bbox) == 4
    img_res = client.get(extracted[0].image_url)
    assert img_res.status_code == 200
    assert img_res.headers["content-type"] == "image/png"

    # 3. Create an existing Study Note to verify append-only preservation
    note_resp = client.post(
        "/api/v1/notes",
        json={
            "title": "운영체제 핵심 단권화",
            "folder_path": "단권화",
            "subject": "cs",
            "content_json": {
                "type": "doc",
                "content": [
                    {"type": "paragraph", "content": [{"type": "text", "text": "기존 수동 작성 내용 보존 확인"}]}
                ],
            },
            "content_md": "기존 수동 작성 내용 보존 확인",
            "citations_map": {"c_existing": {"source_kind": "pdf", "doc_id": doc_id, "page": 1, "quote": "existing"}},
        },
    )
    assert note_resp.status_code == 200
    existing_note_id = note_resp.json()["note_id"]

    # 4. Run /qa/stream with natural-language Chat-to-Note action (page + block + embedded_images)
    meta_payload = {
        "citations": [
            {
                "cite_id": "C1",
                "source_kind": "pdf",
                "block_id": target_block["block_id"],
                "quote": "Paging eliminates external fragmentation using fixed-size frames and page tables.",
            }
        ],
        "python_check_code": "",
        "expected_answer": "",
        "note_action": {
            "should_save": True,
            "target_note_id": existing_note_id,
            "target_note_title": "운영체제 핵심 단권화",
            "create_if_missing": True,
            "section_heading": "페이징 핵심 정리",
            "content_md": "페이징은 고정 크기 프레임을 사용해 외부 단편화를 제거한다.",
            "image_captures": [
                {"mode": "page", "doc_id": doc_id, "page": 1, "label": "1페이지 전체"},
                {"mode": "block", "doc_id": doc_id, "page": 1, "block_id": target_block["block_id"], "label": "페이징 문단 크롭"},
                {"mode": "embedded_images", "doc_id": doc_id, "page": 1, "label": "원본 도식"},
            ],
        },
    }

    async def fake_stream_note_action(self, **kwargs):
        yield {"type": "delta", "text": "요청하신 페이징 정리와 1페이지 캡쳐 및 원본 이미지를 「운영체제 핵심 단권화」에 추가했습니다 [C1].\n"}
        yield {
            "type": "delta",
            "text": "<<<CITATIONS_JSON>>>\n" + jsonlib.dumps(meta_payload, ensure_ascii=False),
        }
        yield {"type": "done", "model_used": "deepseek/deepseek-v4.1-flash-1214"}

    with patch("app.services.llm_client.OpenRouterClient.stream_text", new=fake_stream_note_action):
        resp = client.post(
            "/api/v1/study/qa/stream",
            json={
                "question": "페이징 정리하고 1페이지 캡쳐랑 원본 이미지 추출해서 운영체제 핵심 단권화에 넣어줘",
                "scope": "all",
                "enable_cross_check": True,
                "use_reranker": False,
            },
        )

    assert resp.status_code == 200
    assert "event: answer_done" in resp.text
    assert "event: cross_check" not in resp.text
    assert '"note_action_result"' in resp.text

    # Verify persisted session message contains note_action_result
    sessions = client.get("/api/v1/study/sessions").json()
    sid = sessions[0]["session_id"]
    msgs = client.get(f"/api/v1/study/sessions/{sid}/messages").json()
    asst_msg = next(m for m in msgs if m["role"] == "assistant")
    nar = asst_msg["note_action_result"]
    assert nar is not None
    assert nar["note_id"] == existing_note_id
    assert nar["created_new"] is False
    assert nar["added_citations_count"] == 1
    assert len(nar["added_images"]) == 3

    # Verify append-only note update preserved existing content + citations AND added cropCards + citationChips
    updated_note = client.get(f"/api/v1/notes/{existing_note_id}").json()
    assert "기존 수동 작성 내용 보존 확인" in updated_note["content_md"]
    assert "페이징은 고정 크기 프레임을 사용해 외부 단편화를 제거한다." in updated_note["content_md"]
    assert "c_existing" in updated_note["citations_map"]
    node_types = [n["type"] for n in updated_note["content_json"]["content"]]
    assert node_types.count("cropCard") == 3
    assert "heading" in node_types
    append_rev_id = nar["revision_id"]
    assert append_rev_id is not None

    # 5. Test update_section (preserves sibling content AND preserves existing 3 cropCards!)
    from app.services.note_actions import execute_chat_note_action

    upd_res = execute_chat_note_action(
        note_action={
            "should_save": True,
            "operation": "update_section",
            "target_note_id": existing_note_id,
            "target_heading": "페이징 핵심 정리",
            "section_heading": "페이징 핵심 정리",
            "content_md": "수정된 요약: 페이징은 외부 단편화를 방지하고 내부 단편화만 발생한다.",
        },
        verified_citations=[],
        fallback_answer_md="",
        fallback_heading="페이징 핵심 정리",
    )
    assert upd_res is not None
    assert upd_res["operation"] == "update_section"
    after_upd = client.get(f"/api/v1/notes/{existing_note_id}").json()
    assert "수정된 요약: 페이징은 외부 단편화를 방지" in after_upd["content_md"]
    assert "기존 수동 작성 내용 보존 확인" in after_upd["content_md"]
    assert [n["type"] for n in after_upd["content_json"]["content"]].count("cropCard") == 3

    # 6. Test replace_text (inline safe find/replace)
    rep_res = execute_chat_note_action(
        note_action={
            "should_save": True,
            "operation": "replace_text",
            "target_note_id": existing_note_id,
            "find_text": "내부 단편화만 발생한다",
            "replace_text": "마지막 프레임에서 내부 단편화만 발생한다",
        },
        verified_citations=[],
        fallback_answer_md="",
        fallback_heading="",
    )
    assert rep_res is not None
    assert rep_res["operation"] == "replace_text"
    after_rep = client.get(f"/api/v1/notes/{existing_note_id}").json()
    assert "마지막 프레임에서 내부 단편화만 발생한다" in after_rep["content_md"]

    # 7. Test delete_section + 1-click Undo revert restoring the deleted section!
    del_res = execute_chat_note_action(
        note_action={
            "should_save": True,
            "operation": "delete_section",
            "target_note_id": existing_note_id,
            "target_heading": "페이징 핵심 정리",
        },
        verified_citations=[],
        fallback_answer_md="",
        fallback_heading="",
    )
    assert del_res is not None
    assert del_res["operation"] == "delete_section"
    after_del = client.get(f"/api/v1/notes/{existing_note_id}").json()
    assert "페이징 핵심 정리" not in after_del["content_md"]
    assert "기존 수동 작성 내용 보존 확인" in after_del["content_md"]

    # List revisions & revert the delete_section revision via API
    revs = client.get(f"/api/v1/notes/{existing_note_id}/revisions").json()
    assert len(revs) >= 4
    rev_resp = client.post(f"/api/v1/notes/revisions/{del_res['revision_id']}/revert")
    assert rev_resp.status_code == 200
    assert rev_resp.json()["reverted"] is True
    after_undo = client.get(f"/api/v1/notes/{existing_note_id}").json()
    assert "마지막 프레임에서 내부 단편화만 발생한다" in after_undo["content_md"]

    # Also revert the original SSE append revision -> verify qa_messages syncs reverted=True
    rev_append = client.post(f"/api/v1/notes/revisions/{append_rev_id}/revert")
    assert rev_append.status_code == 200
    msgs_after = client.get(f"/api/v1/study/sessions/{sid}/messages").json()
    asst_after = next(m for m in msgs_after if m["role"] == "assistant")
    assert asst_after["note_action_result"]["reverted"] is True

    # 8. Test reverting a newly created note deletes that created note cleanly
    create_res = execute_chat_note_action(
        note_action={
            "should_save": True,
            "operation": "append",
            "target_note_id": None,
            "target_note_title": "임시 자동생성 노트",
            "create_if_missing": True,
            "section_heading": "임시 섹션",
            "content_md": "임시 내용",
        },
        verified_citations=[],
        fallback_answer_md="",
        fallback_heading="임시 섹션",
    )
    assert create_res is not None and create_res["created_new"] is True
    new_nid = create_res["note_id"]
    assert client.get(f"/api/v1/notes/{new_nid}").status_code == 200
    undo_create = client.post(f"/api/v1/notes/revisions/{create_res['revision_id']}/revert")
    assert undo_create.status_code == 200
    assert undo_create.json()["deleted_created_note"] is True
    assert client.get(f"/api/v1/notes/{new_nid}").status_code == 404


def test_gemini_direct_routing_and_payload(monkeypatch: pytest.MonkeyPatch):
    from app.services.llm_client import OpenRouterClient

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-gemini-key")
    get_settings.cache_clear()

    client = OpenRouterClient()

    # 1. Gemini direct model routes to Google AI Studio OpenAI-compat endpoint without OpenRouter provider block
    ep, headers, is_gem, _ = client._resolve_endpoint("gemini/gemini-helium")
    assert is_gem is True
    assert ep == "https://generativelanguage.googleapis.com/v1beta/openai"
    assert headers["Authorization"] == "Bearer AIza-test-gemini-key"

    gem_payload = client.build_payload(
        messages=[{"role": "user", "content": "test"}],
        model_override="gemini/gemini-4-carbon",
        reasoning_effort="low",
    )
    assert gem_payload["model"] == "gemini-4-carbon"
    assert gem_payload["reasoning_effort"] == "low"
    assert "provider" not in gem_payload

    # 2. OpenRouter model still routes to OpenRouter with price sort locked
    ep_or, headers_or, is_gem_or, _ = client._resolve_endpoint("deepseek/deepseek-v4.1-flash-1214")
    assert is_gem_or is False
    assert "openrouter.ai" in ep_or
    assert headers_or["Authorization"] == "Bearer sk-or-test"
    or_payload = client.build_payload(
        messages=[{"role": "user", "content": "test"}],
        model_override="deepseek/deepseek-v4.1-flash-1214",
        reasoning_effort="low",
    )
    assert or_payload["provider"]["sort"] == "price"
    assert or_payload["reasoning"] == {"effort": "low"}

    # 3. Missing GEMINI_API_KEY produces a clear Korean guidance error
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()
    client_no_gem = OpenRouterClient()
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        client_no_gem._resolve_endpoint("gemini/gemini-helium")

    get_settings.cache_clear()


def test_agentic_rag_planner_quota_and_supplement(client: TestClient, tmp_path: Path):
    import json as jsonlib

    # Build a 3-page PDF covering 3 distinct theorists:
    # Page 1: Bruner, Page 2: Ausubel, Page 3: Gagne (English term only -> triggers supplement retry!)
    pdf_path = tmp_path / "pedagogy_theories.pdf"
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text(
        (50, 70),
        "1. Bruner Discovery Learning\n"
        "Bruner proposed enactive, iconic, and symbolic representation and spiral curriculum.",
        fontsize=12,
    )
    p2 = doc.new_page(width=595, height=842)
    p2.insert_text(
        (50, 70),
        "2. Ausubel Meaningful Reception Learning\n"
        "Ausubel emphasized advance organizers and subsumption theory for meaningful learning.",
        fontsize=12,
    )
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text(
        (50, 70),
        "3. Gagne Conditions of Learning\n"
        "Gagne defined nine events of instruction and five categories of learning outcomes.",
        fontsize=12,
    )
    doc.save(str(pdf_path))
    doc.close()

    with open(pdf_path, "rb") as f:
        up = client.post(
            "/api/v1/documents/upload",
            files={"file": ("pedagogy_theories.pdf", f, "application/pdf")},
            data={"title": "교육학 학습이론", "subject": "pedagogy", "parse_mode": "auto", "run_sync": "true"},
        )
    assert up.status_code == 200
    doc_id = up.json()["doc_id"]
    b1 = client.get(f"/api/v1/documents/{doc_id}/blocks?page=1").json()[0]

    # Planner classifies compound comparison as 'agentic' with 3 axes + alt_query for Gagne
    mock_plan = (
        {
            "mode": "agentic",
            "reason": "브루너·오수벨·가네 3개 학습이론 비교 질문으로 다중 축 병렬 탐색이 필요합니다.",
            "entities": ["Bruner", "Ausubel", "Gagne"],
            "sub_queries": [
                {"label": "브루너 핵심", "query": "Bruner discovery spiral curriculum", "alt_query": "Bruner enactive"},
                {"label": "오수벨 핵심", "query": "Ausubel advance organizers meaningful", "alt_query": "Ausubel subsumption"},
                {"label": "가네 핵심", "query": "ZZZ_NONEXISTENT_KOREAN_TERM", "alt_query": "Gagne nine events instruction"},
            ],
        },
        "deepseek/deepseek-v4.1-flash-1214",
    )

    captured_prompt: list[str] = []

    async def fake_stream(self, messages, **kwargs):
        captured_prompt.append(messages[-1]["content"])
        yield {"type": "delta", "text": "| 학자 | 핵심 |\n|---|---|\n| 브루너 | 발견학습 [C1] |\n"}
        meta = {
            "citations": [
                {
                    "cite_id": "C1",
                    "source_kind": "pdf",
                    "block_id": b1["block_id"],
                    "quote": "Bruner proposed enactive, iconic, and symbolic representation and spiral curriculum.",
                }
            ],
            "python_check_code": "",
            "expected_answer": "",
        }
        yield {"type": "delta", "text": "<<<CITATIONS_JSON>>>\n" + jsonlib.dumps(meta, ensure_ascii=False)}
        yield {"type": "done", "model_used": "deepseek/deepseek-v4.1-flash-1214"}

    with (
        patch("app.services.llm_client.OpenRouterClient.chat_json", new=AsyncMock(return_value=mock_plan)),
        patch("app.services.llm_client.OpenRouterClient.stream_text", new=fake_stream),
    ):
        resp = client.post(
            "/api/v1/study/qa/stream",
            json={
                "question": "브루너, 오수벨, 가네의 학습이론을 비교 정리해줘",
                "scope": "all",
                "rag_mode": "auto",
                "enable_cross_check": False,
                "use_reranker": False,
            },
        )

    assert resp.status_code == 200
    assert "심층 탐색(Agentic)" in resp.text
    assert '"retrieval_trace"' in resp.text

    # Verify ALL 3 pages (Bruner, Ausubel, AND supplemented Gagne!) made it into final LLM context
    assert len(captured_prompt) == 1
    ctx = captured_prompt[0]
    assert "Bruner" in ctx
    assert "Ausubel" in ctx
    assert "Gagne" in ctx

    # Verify persisted retrieval_trace in session messages
    sessions = client.get("/api/v1/study/sessions").json()
    sid = sessions[0]["session_id"]
    msgs = client.get(f"/api/v1/study/sessions/{sid}/messages").json()
    asst = next(m for m in msgs if m["role"] == "assistant")
    trace = asst["retrieval_trace"]
    assert trace is not None
    assert trace["mode"] == "agentic"
    assert len(trace["axes"]) == 3
    assert trace["total_unique_hits"] >= 3


def test_blind_independent_claim_audit_and_pdf_priority(client: TestClient, tmp_path: Path):
    import json as jsonlib

    # 1. Upload an authoritative Reference PDF + create 3 user Study Notes on the same topic
    pdf_path = tmp_path / "discovery_ref.pdf"
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text(
        (50, 70),
        "Bruner Discovery Learning emphasizes active inquiry and structure of knowledge.\n"
        "Ausubel Meaningful Learning uses advance organizers and integrative reconciliation.",
        fontsize=12,
    )
    doc.save(str(pdf_path))
    doc.close()

    with open(pdf_path, "rb") as f:
        up = client.post(
            "/api/v1/documents/upload",
            files={"file": ("discovery_ref.pdf", f, "application/pdf")},
            data={"title": "교육학 정본 교재", "subject": "pedagogy", "parse_mode": "auto", "run_sync": "true"},
        )
    assert up.status_code == 200
    doc_id = up.json()["doc_id"]
    b1 = client.get(f"/api/v1/documents/{doc_id}/blocks?page=1").json()[0]

    for i in range(4):
        client.post(
            "/api/v1/notes",
            json={
                "title": f"내 단권화 노트 {i+1}",
                "folder_path": "단권화",
                "subject": "pedagogy",
                "content_md": f"Bruner discovery learning active inquiry Ausubel advance organizers note {i+1}",
            },
        )

    # Verify scope='all' preserves full PDF top_k slots AND attaches <= 3 separate Study Note auxiliary pointers
    s_all = client.post(
        "/api/v1/search",
        json={"query": "Bruner discovery Ausubel advance organizers", "scope": "all", "top_k": 4, "use_reranker": False},
    ).json()
    note_hits = [h for h in s_all["hits"] if h["source_kind"] == "note"]
    pdf_hits = [h for h in s_all["hits"] if h["source_kind"] == "pdf"]
    assert len(pdf_hits) >= 1
    assert len(note_hits) <= 3

    # 2. Verify true blind parallel independent generation + claim diff table + disagreement PDF re-retrieval
    indep_prompts_seen: list[str] = []

    async def fake_stream_main(self, messages, **kwargs):
        # Verify prompt explicitly separates authoritative PDF vs user Study Note
        assert "정본 참고자료 PDF" in messages[-1]["content"]
        yield {"type": "delta", "text": "UNIQUE_MAIN_SECRET_PHRASE 브루너는 발견학습을 강조합니다 [C1].\n"}
        meta = {
            "citations": [
                {
                    "cite_id": "C1",
                    "source_kind": "pdf",
                    "block_id": b1["block_id"],
                    "quote": "Bruner Discovery Learning emphasizes active inquiry and structure of knowledge.",
                }
            ],
            "python_check_code": "",
            "expected_answer": "",
        }
        yield {"type": "delta", "text": "<<<CITATIONS_JSON>>>\n" + jsonlib.dumps(meta, ensure_ascii=False)}
        yield {"type": "done", "model_used": "deepseek/deepseek-v4.1-flash-1214"}

    call_idx = {"n": 0}

    async def fake_chat_json(self, messages, **kwargs):
        call_idx["n"] += 1
        user_msg = messages[-1]["content"]
        if call_idx["n"] == 1:
            # First call MUST be blind independent claims (MUST NOT see main model's answer!)
            indep_prompts_seen.append(user_msg)
            return (
                {
                    "independent_summary": "브루너는 능동적 탐구, 오수벨은 선행조직자와 통합적 조정을 강조한다.",
                    "claims": [
                        {"topic": "발견학습의 특징", "stance": "능동적 탐구", "evidence_quote": "active inquiry"},
                        {"topic": "학습의 중심 과정", "stance": "수용", "evidence_quote": "advance organizers"},
                        {"topic": "통합적 조정", "stance": "언급", "evidence_quote": "integrative reconciliation"},
                    ],
                },
                "gemini/gemini-helium",
            )
        # Second call is the claim-by-claim comparator
        return (
            {
                "verdict": "conflict",
                "summary": "학습의 중심 과정에서 모델 간 차이가 있어 원문 재검색을 수행했습니다.",
                "claims": [
                    {
                        "topic": "발견학습의 특징",
                        "main_stance": "능동적 탐구",
                        "auditor_stance": "능동적 탐구",
                        "status": "match",
                        "note": "",
                        "search_query": "",
                    },
                    {
                        "topic": "학습의 중심 과정",
                        "main_stance": "발견",
                        "auditor_stance": "수용",
                        "status": "verify_source",
                        "note": "브루너(발견)와 오수벨(수용) 구분 원문 확인 필요",
                        "search_query": "Bruner Discovery Learning active inquiry Ausubel",
                    },
                    {
                        "topic": "통합적 조정",
                        "main_stance": "누락",
                        "auditor_stance": "언급",
                        "status": "supplement",
                        "note": "메인 답변에 통합적 조정 보완 권장",
                        "search_query": "",
                    },
                ],
                "issues": [],
                "corrected_points": ["브루너는 발견학습, 오수벨은 유의미 수용학습 및 통합적 조정"],
            },
            "deepseek/deepseek-v4.1-flash-1214",
        )

    with (
        patch("app.services.llm_client.OpenRouterClient.stream_text", new=fake_stream_main),
        patch("app.services.llm_client.OpenRouterClient.chat_json", new=fake_chat_json),
    ):
        resp = client.post(
            "/api/v1/study/qa/stream",
            json={
                "question": "브루너와 오수벨 비교해줘",
                "scope": "all",
                "rag_mode": "standard",
                "enable_cross_check": True,
                "auditor_model": "gemini/gemini-helium",
                "use_reranker": False,
            },
        )

    assert resp.status_code == 200
    assert "event: cross_check" in resp.text

    # Confirm true blindness: independent model NEVER saw main model's answer!
    assert len(indep_prompts_seen) == 1
    assert "UNIQUE_MAIN_SECRET_PHRASE" not in indep_prompts_seen[0]
    assert "사용자 단권화 노트" not in indep_prompts_seen[0]

    # Confirm persisted claim comparison table + automatic PDF re-retrieval evidence on conflict row
    sessions = client.get("/api/v1/study/sessions").json()
    sid = sessions[0]["session_id"]
    msgs = client.get(f"/api/v1/study/sessions/{sid}/messages").json()
    asst = next(m for m in msgs if m["role"] == "assistant")
    cc = asst["cross_check"]
    assert cc["independent_mode"] is True
    assert cc["verdict"] == "conflict"
    assert len(cc["claims"]) == 3
    assert cc["re_retrieved_count"] >= 1
    conflict_claim = next(c for c in cc["claims"] if c["status"] == "verify_source")
    assert len(conflict_claim["evidence_citations"]) >= 1
    assert conflict_claim["evidence_citations"][0]["source_kind"] == "pdf"
    assert conflict_claim["evidence_citations"][0]["doc_id"] == doc_id


def test_compute_solve_mode_without_docs(client: TestClient):
    import json as jsonlib

    # Even with ZERO uploaded PDFs/notes, a CS calculation/code question proceeds in compute_solve mode
    call_n = {"i": 0}

    async def fake_chat_json(self, messages, **kwargs):
        call_n["i"] += 1
        if call_n["i"] == 1:
            # 1) DeepSeek Planner classifies as compute_solve
            return (
                {
                    "mode": "compute_solve",
                    "reason": "2의 보수 및 비트 연산 계산 문제로 직접 풀이 및 Python 검산이 필요합니다.",
                    "entities": ["2의 보수", "8비트"],
                    "sub_queries": [],
                },
                "deepseek/deepseek-v4.1-flash-1214",
            )
        if call_n["i"] == 2:
            # 2) Blind independent solver
            return (
                {
                    "independent_summary": "8비트 2의 보수로 -18은 11101110이다.",
                    "claims": [{"topic": "8비트 2의 보수 표현", "stance": "11101110", "evidence_quote": ""}],
                },
                "gemini/gemini-helium",
            )
        # 3) Claim comparator
        return (
            {
                "verdict": "pass",
                "summary": "두 모델과 Python 검산 결과가 모두 11101110으로 일치합니다.",
                "claims": [
                    {
                        "topic": "8비트 2의 보수 표현",
                        "main_stance": "11101110",
                        "auditor_stance": "11101110",
                        "status": "match",
                        "note": "",
                        "search_query": "",
                    }
                ],
                "issues": [],
                "corrected_points": [],
            },
            "deepseek/deepseek-v4.1-flash-1214",
        )

    async def fake_stream(self, messages, **kwargs):
        assert "[풀이 모드: compute_solve" in messages[-1]["content"]
        yield {"type": "delta", "text": "> ⚙️ **참고자료 외 직접 풀이**\n\n-18의 8비트 2의 보수는 `11101110`입니다.\n"}
        meta = {
            "citations": [],
            "python_check_code": "print(format((-18) & 0xFF, '08b'))",
            "expected_answer": "11101110",
        }
        yield {"type": "delta", "text": "<<<CITATIONS_JSON>>>\n" + jsonlib.dumps(meta, ensure_ascii=False)}
        yield {"type": "done", "model_used": "gemini/gemini-helium"}

    with (
        patch("app.services.llm_client.OpenRouterClient.chat_json", new=fake_chat_json),
        patch("app.services.llm_client.OpenRouterClient.stream_text", new=fake_stream),
    ):
        resp = client.post(
            "/api/v1/study/qa/stream",
            json={
                "question": "십진수 -18을 8비트 2의 보수로 표현하면?",
                "scope": "all",
                "rag_mode": "auto",
                "enable_cross_check": True,
                "auditor_model": "gemini/gemini-helium",
                "use_reranker": False,
            },
        )

    assert resp.status_code == 200
    assert "event: answer_done" in resp.text
    assert "event: cross_check" in resp.text

    sessions = client.get("/api/v1/study/sessions").json()
    sid = sessions[0]["session_id"]
    msgs = client.get(f"/api/v1/study/sessions/{sid}/messages").json()
    asst = next(m for m in msgs if m["role"] == "assistant")
    assert asst["retrieval_trace"]["mode"] == "compute_solve"
    assert asst["python_check"]["matches_expected"] is True
    assert asst["python_check"]["stdout"].strip() == "11101110"
    assert asst["cross_check"]["independent_mode"] is True
    assert asst["cross_check"]["verdict"] == "pass"


def test_multimodal_image_chat_and_zero_hit_fallback(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """
    Verifies:
      1) Zero-hit general theory questions (0 uploaded PDFs) NEVER dead-end — they answer cleanly
         with the zero-hit banner AND still run blind independent cross-check.
      2) Multimodal image chat (base64 PNG) persists the image to `data/chat_images/`, serves it
         via `/api/v1/study/images/{filename}`, sends OpenAI-compatible `image_url` payloads to
         BOTH main LLM and blind independent auditor, auto-routes away from text-only models
         (`deepseek/*`), and restores `images` on session reload.
    """
    import base64
    import json as jsonlib
    from app.services.llm_client import OpenRouterClient, has_image_content

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-gemini")
    get_settings.cache_clear()

    # Unit-verify smart vision routing away from text-only DeepSeek
    orc = OpenRouterClient()
    assert orc.pick_vision_model("deepseek/deepseek-v4.1-flash-1214") == "gemini/gemini-helium"
    assert (
        orc.pick_vision_model(
            "deepseek/deepseek-v4.1-flash-1214",
            avoid_model="gemini/gemini-helium",
        )
        == "z-ai/glm-5.3"
    )
    assert orc.pick_vision_model("z-ai/glm-5.3-flash") == "z-ai/glm-5.3-flash"

    # 1) Zero-hit general theory fallback with 0 PDFs uploaded
    async def fake_chat_json_zero_hit(self, messages, **kwargs):
        sys_txt = messages[0]["content"]
        if "RAG 검색 전략 플래너" in sys_txt:
            return (
                {"mode": "standard", "reason": "단일 개념 질문", "entities": ["가네"], "sub_queries": []},
                "deepseek/deepseek-v4.1-flash-1214",
            )
        if "독립 검증 모델" in sys_txt:
            return (
                {
                    "independent_summary": "가네의 9가지 수업사태는 주의획득부터 파지와 전이 촉진까지 구성된다.",
                    "claims": [{"topic": "가네 수업사태 단계 수", "stance": "9단계", "evidence_quote": ""}],
                },
                "z-ai/glm-5.3-flash",
            )
        return (
            {
                "verdict": "pass",
                "summary": "일반 전공 지식 기준 핵심 내용이 일치합니다.",
                "claims": [
                    {
                        "topic": "가네 수업사태 단계 수",
                        "main_stance": "9단계",
                        "auditor_stance": "9단계",
                        "status": "match",
                        "note": "",
                        "search_query": "",
                    }
                ],
                "issues": [],
                "corrected_points": [],
            },
            "deepseek/deepseek-v4.1-flash-1214",
        )

    async def fake_stream_zero_hit(self, messages, **kwargs):
        assert "[참고자료 미일치 모드" in messages[-1]["content"]
        yield {
            "type": "delta",
            "text": "> 💡 **참고자료 미일치** — 일반 전공 지식 기준 설명입니다.\n\n가네의 수업사태는 9단계로 구성됩니다.\n",
        }
        yield {"type": "delta", "text": '<<<CITATIONS_JSON>>>\n{"citations": [], "python_check_code": "", "expected_answer": ""}'}
        yield {"type": "done", "model_used": "gemini/gemini-helium"}

    with (
        patch("app.services.llm_client.OpenRouterClient.chat_json", new=fake_chat_json_zero_hit),
        patch("app.services.llm_client.OpenRouterClient.stream_text", new=fake_stream_zero_hit),
    ):
        resp_zero = client.post(
            "/api/v1/study/qa/stream",
            json={
                "question": "가네의 9가지 수업사태 알려줘",
                "scope": "all",
                "rag_mode": "auto",
                "enable_cross_check": True,
                "auditor_model": "z-ai/glm-5.3-flash",
                "use_reranker": False,
            },
        )
    assert resp_zero.status_code == 200
    assert "참고자료 미일치" in resp_zero.text
    assert "관련 문서를 찾지 못했습니다" not in resp_zero.text
    assert "event: cross_check" in resp_zero.text

    # 2) Multimodal image chat (1x1 valid PNG data URL, empty text -> default prompt + vision payload to both models)
    tiny_png_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    tiny_png_data_url = "data:image/png;base64," + base64.b64encode(tiny_png_bytes).decode("ascii")

    seen_main_has_img = False
    seen_indep_has_img = False
    seen_indep_model = ""

    async def fake_chat_json_mm(self, messages, **kwargs):
        nonlocal seen_indep_has_img, seen_indep_model
        sys_txt = messages[0]["content"]
        if "독립 검증 모델" in sys_txt:
            seen_indep_has_img = has_image_content(messages)
            seen_indep_model = str(kwargs.get("model_override") or "")
            return (
                {
                    "independent_summary": "NAND 게이트 출력은 NOT(A AND B)이다.",
                    "claims": [{"topic": "출력식", "stance": "Y = (AB)'", "evidence_quote": ""}],
                },
                seen_indep_model,
            )
        return (
            {
                "verdict": "pass",
                "summary": "두 멀티모달 모델 모두 동일한 회로 출력식을 도출했습니다.",
                "claims": [
                    {
                        "topic": "출력식",
                        "main_stance": "Y = (AB)'",
                        "auditor_stance": "Y = (AB)'",
                        "status": "match",
                        "note": "",
                        "search_query": "",
                    }
                ],
                "issues": [],
                "corrected_points": [],
            },
            "deepseek/deepseek-v4.1-flash-1214",
        )

    async def fake_stream_mm(self, messages, **kwargs):
        nonlocal seen_main_has_img
        seen_main_has_img = has_image_content(messages)
        yield {"type": "delta", "text": "첨부된 회로의 출력식은 `Y = (AB)'`입니다.\n"}
        meta = {
            "citations": [],
            "python_check_code": "print([(a,b,int(not(a and b))) for a in (0,1) for b in (0,1)])",
            "expected_answer": "[(0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0)]",
        }
        yield {"type": "delta", "text": "<<<CITATIONS_JSON>>>\n" + jsonlib.dumps(meta, ensure_ascii=False)}
        yield {"type": "done", "model_used": "gemini/gemini-helium"}

    with (
        patch("app.services.llm_client.OpenRouterClient.chat_json", new=fake_chat_json_mm),
        patch("app.services.llm_client.OpenRouterClient.stream_text", new=fake_stream_mm),
    ):
        resp_mm = client.post(
            "/api/v1/study/qa/stream",
            json={
                "question": "",
                "images": [tiny_png_data_url],
                "scope": "all",
                "llm_model": "deepseek/deepseek-v4.1-flash-1214",
                "enable_cross_check": True,
                "auditor_model": "deepseek/deepseek-v4.1-flash-1214",
                "use_reranker": False,
            },
        )
    assert resp_mm.status_code == 200
    assert seen_main_has_img is True
    assert seen_indep_has_img is True
    # Since main text-only DeepSeek auto-routes to gemini/gemini-helium, auditor avoids duplicating gemini/gemini-helium!
    assert seen_indep_model == "z-ai/glm-5.3"
    assert "event: cross_check" in resp_mm.text

    # Verify image persisted & served cleanly via /api/v1/study/images/{filename}
    sessions = client.get("/api/v1/study/sessions").json()
    mm_sid = next(s["session_id"] for s in sessions if s["title"] == "[이미지 질문]")
    msgs = client.get(f"/api/v1/study/sessions/{mm_sid}/messages").json()
    user_msg = next(m for m in msgs if m["role"] == "user")
    assert len(user_msg["images"]) == 1
    img_url = user_msg["images"][0]
    assert img_url.startswith("/api/v1/study/images/chat_")
    img_resp = client.get(img_url)
    assert img_resp.status_code == 200
    assert img_resp.content == tiny_png_bytes

    # Security check: reject path traversal
    assert client.get("/api/v1/study/images/..%2Fstudy.db").status_code in (400, 404)


def test_conservative_table_precheck_and_parallel_voyage_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Verifies:
      1) `_page_might_have_table` skips pure-prose pages while NEVER missing a ruled table
         (even a minimal 2-rule booktabs table), and `parse_digital_pages_pymupdf` extracts tables intact.
      2) Parallel multi-batch Voyage embedding preserves exact input order across > 96 chunks.
    """
    import fitz
    from app.services.ingestion.pymupdf_parser import _page_might_have_table, parse_digital_pages_pymupdf
    from app.services.retrieval.embeddings import EmbeddingService

    pdf_path = tmp_path / "table_check.pdf"
    doc = fitz.open()
    # Page 1: Pure prose (0 vector drawings)
    p1 = doc.new_page()
    p1.insert_text((50, 80), "Pure prose page with no table rules at all.")
    # Page 2: Ruled 2x2 table
    p2 = doc.new_page()
    p2.draw_rect(fitz.Rect(50, 60, 350, 120))
    p2.draw_line((50, 90), (350, 90))
    p2.draw_line((200, 60), (200, 120))
    p2.insert_text((60, 80), "Algorithm")
    p2.insert_text((210, 80), "Complexity")
    p2.insert_text((60, 110), "Quicksort")
    p2.insert_text((210, 110), "O(n log n)")
    doc.save(str(pdf_path))
    doc.close()

    with fitz.open(str(pdf_path)) as check_doc:
        assert _page_might_have_table(check_doc[0]) is False
        assert _page_might_have_table(check_doc[1]) is True

    blocks = parse_digital_pages_pymupdf(pdf_path, "doc_tbl_test", [1, 2])
    assert any(b.page == 1 and "Pure prose page" in b.text for b in blocks)
    assert any(b.page == 2 and b.block_type == "table" and "Quicksort" in b.text for b in blocks)

    # Verify parallel Voyage batching preserves exact chunk order across 3 batches (210 items > 96*2)
    monkeypatch.setenv("EMBEDDING_BACKEND", "voyage")
    monkeypatch.setenv("VOYAGE_API_KEY", "pa-test-key")
    get_settings.cache_clear()

    def fake_post(self, url, headers, payload, timeout, client=None):
        batch = payload["input"]
        out = []
        for idx, txt in enumerate(batch):
            num = float(int(txt.split("_")[-1]))
            out.append({"index": idx, "embedding": [num, 1.0, 0.0, 0.0]})
        return {"data": list(reversed(out))}  # reversed order to verify index sorting too

    svc = EmbeddingService()
    texts = [f"chunk_{i}" for i in range(210)]
    with patch.object(EmbeddingService, "_post_with_retry", new=fake_post):
        vecs = svc.embed_texts(texts)

    assert vecs.shape == (210, 4)
    # Check normalized ratios strictly increase monotonically with chunk index 0..209
    ratios = [float(vecs[i, 0] / vecs[i, 1]) for i in range(210)]
    for i in range(210):
        assert abs(ratios[i] - float(i)) < 1e-4


def test_opengateway_deepseek_routing_and_openrouter_preservation(monkeypatch: pytest.MonkeyPatch):
    """
    Verifies:
      1) When OPENGATEWAY_API_KEY is set, all `deepseek/*` models (including legacy
         `deepseek/deepseek-v4.1-flash-1214` and `deepseek/deepseek-v4.1-flash-eco`) route
         directly to `https://apis.opengateway.ai/v1` with Bearer auth and clean OpenAI payload.
      2) Non-DeepSeek models (`z-ai/glm-5.3-flash`, `anthropic/claude-haiku-5.5`) remain on
         OpenRouter with `provider.sort='price'`, and `gemini/*` remains on Google AI Studio.
      3) When OPENGATEWAY_API_KEY is empty, `deepseek/deepseek-v4.1-flash-eco` gracefully falls
         back to `deepseek/deepseek-v4.1-flash-1214` on OpenRouter.
    """
    from app.services.llm_client import OpenRouterClient

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-test-gemini")
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "ogt-test-key")
    monkeypatch.setenv("OPENGATEWAY_BASE_URL", "https://apis.opengateway.ai/v1")
    monkeypatch.setenv("OPENGATEWAY_DEEPSEEK_MODEL", "deepseek/deepseek-v4.1-flash-eco")
    get_settings.cache_clear()

    client = OpenRouterClient()

    # 1. DeepSeek routes directly to OpenGateway Eco without OpenRouter provider block
    ep, headers, is_gem, chosen = client._resolve_endpoint("deepseek/deepseek-v4.1-flash-1214")
    assert is_gem is False
    assert ep == "https://apis.opengateway.ai/v1"
    assert headers["Authorization"] == "Bearer ogt-test-key"
    assert chosen == "deepseek/deepseek-v4.1-flash-eco"

    og_payload = client.build_payload(
        messages=[{"role": "user", "content": "test"}],
        model_override="deepseek/deepseek-v4.1-flash-eco",
    )
    assert og_payload["model"] == "deepseek/deepseek-v4.1-flash-eco"
    assert "provider" not in og_payload
    assert "reasoning" not in og_payload
    # DeepSeek Eco supports image input natively on OpenGateway!
    assert client.pick_vision_model("deepseek/deepseek-v4.1-flash-eco") == "deepseek/deepseek-v4.1-flash-eco"

    # 2. Other models stay on OpenRouter with price sort locked
    ep_glm, headers_glm, _, _ = client._resolve_endpoint("z-ai/glm-5.3-flash")
    assert "openrouter.ai" in ep_glm
    assert headers_glm["Authorization"] == "Bearer sk-or-test"
    glm_payload = client.build_payload(
        messages=[{"role": "user", "content": "test"}],
        model_override="z-ai/glm-5.3-flash",
    )
    assert glm_payload["provider"]["sort"] == "price"

    # 3. Gemini stays on Google AI Studio direct
    ep_gem, _, is_gem_flag, _ = client._resolve_endpoint("gemini/gemini-helium")
    assert is_gem_flag is True
    assert "generativelanguage.googleapis.com" in ep_gem

    # 4. When OPENGATEWAY_API_KEY is unset, eco gracefully falls back to OpenRouter 1214
    monkeypatch.setenv("OPENGATEWAY_API_KEY", "")
    get_settings.cache_clear()
    client_no_og = OpenRouterClient()
    ep_fb, _, _, chosen_fb = client_no_og._resolve_endpoint("deepseek/deepseek-v4.1-flash-eco")
    assert "openrouter.ai" in ep_fb
    assert chosen_fb == "deepseek/deepseek-v4.1-flash-1214"


def test_pydantic_ai_harness_tools_history_and_usage(client: TestClient):
    """
    Exercises the REAL Pydantic AI execution harness (`create_study_agent` + `FunctionModel`):
      1) Native tool calling: `run_python_check` executes in our sandbox and populates `deps.python_results`.
      2) Multi-turn session history & automatic compaction (`load_session_history`).
      3) Real token usage persistence & aggregation via `GET /api/v1/study/usage`.
    """
    import asyncio
    import json as jsonlib
    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel
    from app.db import get_db, utc_now_iso
    from app.services.study_agent import (
        StudyAgentDeps,
        create_study_agent,
        load_session_history,
    )

    # 1. Seed a 14-message session to verify history loading + automatic compaction of older turns
    db = get_db()
    sid = "ses_hist_compact"
    now = utc_now_iso()
    db.execute(
        "INSERT INTO qa_sessions (session_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
        (sid, "멀티턴 테스트", now, now),
    )
    for i in range(7):
        db.execute(
            "INSERT INTO qa_messages (message_id, session_id, role, content_md, created_at) VALUES (?, ?, 'user', ?, ?)",
            (f"m_u_{i}", sid, f"질문 번호 {i}번 내용", f"2026-12-27T00:0{i}:00+00:00"),
        )
        db.execute(
            "INSERT INTO qa_messages (message_id, session_id, role, content_md, usage_json, model_used, created_at) VALUES (?, ?, 'assistant', ?, ?, ?, ?)",
            (
                f"m_a_{i}",
                sid,
                f"답변 번호 {i}번 핵심 설명",
                jsonlib.dumps({"request_tokens": 1000, "response_tokens": 300, "total_tokens": 1300}),
                "deepseek/deepseek-v4.1-flash-eco",
                f"2026-12-27T00:0{i}:30+00:00",
            ),
        )

    history = load_session_history(sid, max_recent_messages=6)
    assert len(history) == 8  # 2 compacted summary messages + 6 recent messages
    assert "[이전 대화 요약" in str(history[0].parts[0].content)

    # 2. Verify `/api/v1/study/usage` aggregates recorded token usage cleanly
    usage_resp = client.get("/api/v1/study/usage")
    assert usage_resp.status_code == 200
    u_data = usage_resp.json()
    assert u_data["messages_tracked"] == 7
    assert u_data["request_tokens"] == 7000
    assert u_data["response_tokens"] == 2100
    assert u_data["total_tokens"] == 9100
    assert "deepseek/deepseek-v4.1-flash-eco" in u_data["by_model"]

    # 3. Run real Pydantic AI Agent with FunctionModel invoking `run_python_check` tool!
    def scripted_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # First turn: invoke `run_python_check` tool; second turn: emit final answer using stdout!
        has_tool_return = any(
            getattr(part, "part_kind", "") == "tool-return"
            for msg in messages
            for part in getattr(msg, "parts", [])
        )
        if not has_tool_return:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name="run_python_check",
                        args={"code": "print(2 ** 10)", "expected_answer": "1024"},
                    )
                ]
            )
        return ModelResponse(parts=[TextPart(content="Python 실행 결과 2^10 = 1024로 검증되었습니다.")])

    deps = StudyAgentDeps(enable_python_check=True)
    agent = create_study_agent("테스트 튜터")
    result = asyncio.run(
        agent.run(
            "2의 10승 계산하고 Python으로 검산해줘",
            deps=deps,
            model=FunctionModel(scripted_model),
            message_history=history,
        )
    )
    assert "1024" in result.output
    assert len(deps.python_results) == 1
    assert deps.python_results[0].executed is True
    assert deps.python_results[0].matches_expected is True
    assert "python_check" in deps.tool_calls


def test_adhoc_chat_file_attachments_not_in_library(client: TestClient, tmp_path: Path):
    """
    Verifies ChatGPT/Gemini-style ad-hoc file uploads in Chat:
      1) Uploading a problem PDF (with text + diagram drawings), a `.py` code file, and a `.docx`
         via `POST /api/v1/study/attachments` extracts text & renders PDF diagram PNGs,
         while NEVER adding anything to the permanent RAG Library (`/api/v1/documents`).
      2) Sending a Q&A turn with `attachment_ids` (even with empty text!) injects the extracted
         file contents + rendered PDF diagram images into BOTH the main LLM and blind auditor,
         and persists clickable attachment metadata on the user message.
    """
    import io
    import json as jsonlib
    import zipfile
    import fitz
    from app.services.llm_client import has_image_content

    # 1. Build an ad-hoc problem PDF (text + vector logic-circuit-style drawing -> triggers visual render!)
    pdf_doc = fitz.open()
    page = pdf_doc.new_page()
    page.insert_text((60, 80), "2026 Exam Problem 3: Simplify F(A,B) from the circuit below.")
    for i in range(22):
        page.draw_line((60 + i * 10, 120), (60 + i * 10, 240))
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    resp_pdf = client.post(
        "/api/v1/study/attachments",
        files={"file": ("exam_prob3.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp_pdf.status_code == 200
    att_pdf = resp_pdf.json()
    assert att_pdf["kind"] == "pdf"
    assert att_pdf["page_count"] == 1
    assert att_pdf["text_chars"] > 10
    assert att_pdf["preview_image_count"] == 1

    # 2. Upload an ad-hoc Python code file
    code_bytes = b"def mystery(n):\n    return n * (n + 1) // 2\nprint(mystery(10))\n"
    resp_code = client.post(
        "/api/v1/study/attachments",
        files={"file": ("mystery.py", code_bytes, "text/x-python")},
    )
    assert resp_code.status_code == 200
    att_code = resp_code.json()
    assert att_code["kind"] == "code"

    # 3. Upload a minimal valid DOCX file
    docx_buf = io.BytesIO()
    with zipfile.ZipFile(docx_buf, "w") as zf:
        zf.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body><w:p><w:r><w:t>교육학 서술형 모의문항: 선행조직자</w:t></w:r></w:p></w:body></w:document>",
        )
    resp_docx = client.post(
        "/api/v1/study/attachments",
        files={
            "file": (
                "essay.docx",
                docx_buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert resp_docx.status_code == 200
    att_docx = resp_docx.json()
    assert att_docx["kind"] == "docx"
    assert att_docx["text_chars"] > 5

    # CRITICAL: Permanent Library MUST remain completely untouched (0 documents!)
    assert client.get("/api/v1/documents").json() == []

    # Verify attachment file serving & path traversal protection
    assert client.get(att_code["url"]).status_code == 200
    assert client.get("/api/v1/study/attachments/..%2Fstudy.db").status_code in (400, 404)

    # 4. Ask Q&A referencing all 3 ad-hoc attachments with empty text
    seen_main_prompt = ""
    seen_main_has_img = False
    seen_auditor_has_img = False

    async def fake_chat_json(self, messages, **kwargs):
        nonlocal seen_auditor_has_img
        sys_txt = messages[0]["content"]
        if "독립 검증 모델" in sys_txt:
            seen_auditor_has_img = has_image_content(messages)
            return (
                {
                    "independent_summary": "mystery(10)의 출력은 55이다.",
                    "claims": [{"topic": "mystery(10) 출력", "stance": "55", "evidence_quote": ""}],
                },
                "z-ai/glm-5.3-flash",
            )
        return (
            {
                "verdict": "pass",
                "summary": "첨부 파일 분석 결과가 일치합니다.",
                "claims": [
                    {
                        "topic": "mystery(10) 출력",
                        "main_stance": "55",
                        "auditor_stance": "55",
                        "status": "match",
                        "note": "",
                        "search_query": "",
                    }
                ],
                "issues": [],
                "corrected_points": [],
            },
            "deepseek/deepseek-v4.1-flash-eco",
        )

    async def fake_stream(self, messages, **kwargs):
        nonlocal seen_main_prompt, seen_main_has_img
        seen_main_has_img = has_image_content(messages)
        user_content = messages[-1]["content"]
        if isinstance(user_content, list):
            seen_main_prompt = next((p["text"] for p in user_content if p.get("type") == "text"), "")
        else:
            seen_main_prompt = str(user_content)
        yield {"type": "delta", "text": "첨부된 `mystery.py`의 `mystery(10)` 결과는 `55`입니다.\n"}
        meta = {
            "citations": [],
            "python_check_code": "print(10 * 11 // 2)",
            "expected_answer": "55",
        }
        yield {"type": "delta", "text": "<<<CITATIONS_JSON>>>\n" + jsonlib.dumps(meta, ensure_ascii=False)}
        yield {"type": "done", "model_used": "deepseek/deepseek-v4.1-flash-eco"}

    with (
        patch("app.services.llm_client.OpenRouterClient.chat_json", new=fake_chat_json),
        patch("app.services.llm_client.OpenRouterClient.stream_text", new=fake_stream),
    ):
        resp_qa = client.post(
            "/api/v1/study/qa/stream",
            json={
                "question": "",
                "attachment_ids": [
                    att_pdf["attachment_id"],
                    att_code["attachment_id"],
                    att_docx["attachment_id"],
                ],
                "scope": "all",
                "enable_cross_check": True,
                "auditor_model": "z-ai/glm-5.3-flash",
                "use_reranker": False,
            },
        )

    assert resp_qa.status_code == 200
    assert "exam_prob3.pdf" in seen_main_prompt
    assert "def mystery(n):" in seen_main_prompt
    assert "선행조직자" in seen_main_prompt
    assert seen_main_has_img is True
    assert seen_auditor_has_img is True

    # Verify session message persisted attachments metadata
    sessions = client.get("/api/v1/study/sessions").json()
    sid = sessions[0]["session_id"]
    msgs = client.get(f"/api/v1/study/sessions/{sid}/messages").json()
    u_msg = next(m for m in msgs if m["role"] == "user")
    assert len(u_msg["attachments"]) == 3
    assert u_msg["attachments"][0]["filename"] == "exam_prob3.pdf"


def test_hwpx_and_hwp_chat_attachments(client: TestClient):
    """
    Verifies Korean HWPX (OWPML ZIP+XML + embedded BinData image extraction),
    HWP 5.0 UTF-16LE `HWPTAG_PARA_TEXT` decoding, and the 100MB attachment limit.
    """
    import io
    import zipfile
    from PIL import Image
    from app.services.chat_attachments import (
        MAX_ATTACHMENT_BYTES,
        _decode_hwp_para_text,
        load_attachments_for_qa,
    )

    assert MAX_ATTACHMENT_BYTES == 100 * 1024 * 1024

    # 1. Build a realistic HWPX archive with Korean exam text, a 2x2 table, and an embedded diagram PNG (> 2.5KB)
    img_buf = io.BytesIO()
    Image.effect_noise((120, 120), 80.0).convert("RGB").save(img_buf, format="PNG")
    png_bytes = img_buf.getvalue()
    assert len(png_bytes) > 2500

    hwpx_buf = io.BytesIO()
    with zipfile.ZipFile(hwpx_buf, "w") as zf:
        zf.writestr("mimetype", "application/hwp+zip")
        zf.writestr(
            "Contents/section0.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<hs:sec xmlns:hs="http://www.hancom.co.kr/hwpml/2011/section" '
            'xmlns:hp="http://www.hancom.co.kr/hwpml/2011/paragraph">'
            "<hp:p><hp:run><hp:t>2026학년도 정보·컴퓨터 임용 기출 4번: 가상메모리 페이지 교체</hp:t></hp:run></hp:p>"
            "<hp:p><hp:run><hp:t>LRU 알고리즘의 페이지 폴트 횟수를 구하시오.</hp:t></hp:run></hp:p>"
            "<hp:tbl>"
            "<hp:tr><hp:tc><hp:subList><hp:p><hp:run><hp:t>알고리즘</hp:t></hp:run></hp:p></hp:subList></hp:tc>"
            "<hp:tc><hp:subList><hp:p><hp:run><hp:t>특징</hp:t></hp:run></hp:p></hp:subList></hp:tc></hp:tr>"
            "<hp:tr><hp:tc><hp:subList><hp:p><hp:run><hp:t>LRU</hp:t></hp:run></hp:p></hp:subList></hp:tc>"
            "<hp:tc><hp:subList><hp:p><hp:run><hp:t>최근 최소 사용 교체</hp:t></hp:run></hp:p></hp:subList></hp:tc></hp:tr>"
            "</hp:tbl>"
            "</hs:sec>",
        )
        zf.writestr("BinData/image1.png", png_bytes)

    resp = client.post(
        "/api/v1/study/attachments",
        files={"file": ("2026_기출문제.hwpx", hwpx_buf.getvalue(), "application/hwp+zip")},
    )
    assert resp.status_code == 200
    att = resp.json()
    assert att["kind"] == "hwpx"
    assert att["text_chars"] > 20
    assert att["preview_image_count"] == 1

    metas, prompt_block, img_urls = load_attachments_for_qa([att["attachment_id"]])
    assert len(metas) == 1
    assert "가상메모리 페이지 교체" in prompt_block
    assert "최근 최소 사용 교체" in prompt_block
    assert len(img_urls) == 1
    assert img_urls[0].startswith("data:image/png;base64,")

    # 2. Verify HWP 5.0 UTF-16LE record decoder strips 16-byte extended control codes cleanly
    hwp_payload = (
        "교육과정".encode("utf-16le")
        + (b"\x0b\x00" + b"\x00" * 14)  # 16-byte inline table/drawing control code (tag 11)
        + " 핵심 원리".encode("utf-16le")
    )
    assert _decode_hwp_para_text(hwp_payload) == "교육과정 핵심 원리"


def test_pre_ocr_scanned_pdf_detection_and_noise_block_filtering(tmp_path: Path):
    """
    Verifies:
      1) A pre-OCR'd scanned PDF (full-page scan image + long invisible `render_mode=3` OCR text)
         is routed to `ocr` (`pre_ocr_scanned_pdf`) so GLM-OCR replaces the broken embedded OCR text!
      2) A true digital PDF (even with a large background image + visible `render_mode=0` text)
         stays `digital` (zero false positives).
      3) Standalone punctuation noise blocks (`{`, `}`) are skipped by both PyMuPDF parser & chunker.
    """
    import io
    import fitz
    from PIL import Image
    from app.services.ingestion.classifier import classify_pdf_pages
    from app.services.ingestion.pymupdf_parser import parse_digital_pages_pymupdf
    from app.services.ingestion.chunker import build_pdf_chunks
    from app.models import ParsedBlock

    img_buf = io.BytesIO()
    Image.new("RGB", (400, 600), (245, 245, 245)).save(img_buf, format="PNG")
    img_bytes = img_buf.getvalue()

    pdf_path = tmp_path / "pre_ocr_test.pdf"
    doc = fitz.open()

    # Page 1: Pre-OCR'd scan (full-page image + long invisible render_mode=3 text) -> MUST route to OCR!
    p1 = doc.new_page(width=595, height=842)
    p1.insert_image(fitz.Rect(10, 10, 585, 832), stream=img_bytes)
    p1.insert_textbox(
        fitz.Rect(40, 40, 550, 780),
        "Hidden low quality OCR text layer embedded on top of a scanned textbook page. " * 12,
        render_mode=3,
    )

    # Page 2: True digital slide (full-page background + visible render_mode=0 text) -> MUST stay digital!
    p2 = doc.new_page(width=595, height=842)
    p2.insert_image(fitz.Rect(10, 10, 585, 832), stream=img_bytes)
    p2.insert_textbox(
        fitz.Rect(40, 40, 550, 780),
        "Clean digital textbook content rendered visibly with normal PDF font glyphs. " * 12,
        render_mode=0,
    )

    # Page 3: Pure punctuation noise `{`, `}` plus real paragraph
    p3 = doc.new_page(width=595, height=842)
    p3.insert_text((50, 80), "{", fontname="cour", fontsize=14)
    p3.insert_text((50, 110), "}", fontname="cour", fontsize=14)
    p3.insert_text((50, 160), "Real operating system scheduling paragraph.")

    doc.save(str(pdf_path))
    doc.close()

    cls = classify_pdf_pages(pdf_path, mode="auto")
    assert cls[0].route == "ocr"
    assert "pre_ocr_scanned_pdf" in cls[0].reason
    assert cls[1].route == "digital"

    blocks = parse_digital_pages_pymupdf(pdf_path, "doc_noise", [3])
    assert all(b.text.strip() not in ("{", "}") for b in blocks)
    assert any("Real operating system" in b.text for b in blocks)

    # Chunker also drops standalone punctuation blocks if any ever arrive
    chunks = build_pdf_chunks(
        "doc_noise",
        "Stallings OS",
        "cs",
        [
            ParsedBlock(block_id="b1", doc_id="doc_noise", page=1, text="{", block_type="code"),
            ParsedBlock(block_id="b2", doc_id="doc_noise", page=1, text="}", block_type="code"),
            ParsedBlock(block_id="b3", doc_id="doc_noise", page=1, text="Virtual memory paging overview", block_type="paragraph"),
        ],
    )
    assert len(chunks) == 1
    assert "Virtual memory" in chunks[0]["text"]












