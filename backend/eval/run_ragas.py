"""
Ragas Evaluation Harness for RAG-Notebook.

Evaluates our live Retrieval + Pydantic AI StudyAgent pipeline on a golden exam dataset
using:
  - Ragas metrics: Faithfulness, ContextRecall, ContextPrecision, ResponseRelevancy
    (powered by OpenGateway / OpenRouter / Gemini LLM + our own Voyage AI Embeddings — zero local GPU!)
  - Native RAG-Notebook metrics: Citation Verification Rate, Python Check Rate, Latency, Token Usage.

Usage:
  # Install optional eval extra once:
  pip install -e ".[eval]"

  # Run evaluation (writes Markdown + JSON scorecard to backend/eval/results/):
  python -m eval.run_ragas --dataset eval/golden_dataset.example.json --limit 6
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure backend root is on sys.path when executed directly
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.models import QaRequest, SearchRequest
from app.routers.study import ask_study_qa
from app.services.llm_client import OpenRouterClient
from app.services.retrieval.embeddings import get_embedding_service
from app.services.retrieval.hybrid import get_retriever


def _build_voyage_ragas_embeddings():
    """Lightweight Ragas embeddings adapter backed directly by our Voyage AI EmbeddingService."""
    from ragas.embeddings import BaseRagasEmbeddings

    svc = get_embedding_service()

    class VoyageRagasEmbeddings(BaseRagasEmbeddings):
        def embed_query(self, text: str) -> list[float]:
            return svc.embed_query(text).tolist()

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            mat = svc.embed_texts(texts)
            return [row.tolist() for row in mat]

        async def aembed_query(self, text: str) -> list[float]:
            return await asyncio.to_thread(self.embed_query, text)

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return await asyncio.to_thread(self.embed_documents, texts)

    return VoyageRagasEmbeddings()


def _build_ragas_judge_llm(judge_model: str | None = None):
    """Wire Ragas LLM-as-a-Judge directly to OpenGateway / OpenRouter / Gemini via OpenAI client."""
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    orc = OpenRouterClient()
    endpoint_base, headers, is_gemini, resolved = orc._resolve_endpoint(judge_model)
    auth_val = headers.get("Authorization", "")
    api_key = auth_val[7:].strip() if auth_val.lower().startswith("bearer ") else auth_val
    wire_model = orc.strip_gemini_prefix(resolved) if is_gemini else resolved
    client = AsyncOpenAI(base_url=endpoint_base, api_key=api_key)
    return llm_factory(wire_model, client=client), resolved


async def _collect_samples(
    items: list[dict[str, Any]],
    model_override: str | None,
    enable_cross_check: bool,
) -> list[dict[str, Any]]:
    retriever = get_retriever()
    records: list[dict[str, Any]] = []

    for idx, item in enumerate(items, start=1):
        q = str(item["question"]).strip()
        gt = str(item.get("ground_truth") or "").strip()
        print(f"[{idx}/{len(items)}] Evaluating: {q[:64]}...")

        t0 = time.perf_counter()
        resp = await ask_study_qa(
            QaRequest(
                question=q,
                scope="all",
                top_k=8,
                llm_model=model_override,
                rag_mode="auto",
                enable_python_check=True,
                enable_cross_check=enable_cross_check,
                use_reranker=True,
            )
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)

        # Snapshot retrieved contexts for Ragas ContextRecall / ContextPrecision / Faithfulness
        hits = retriever.search(
            SearchRequest(query=q, scope="pdf", top_k=6, use_reranker=True)
        ).hits
        contexts = [h.text for h in hits] or ["(참고자료 미일치 — 일반 전공 지식/직접 풀이)"]

        total_cites = len(resp.citations)
        verified_cites = sum(1 for c in resp.citations if c.verification_status == "verified")
        cite_rate = (verified_cites / total_cites) if total_cites > 0 else None

        records.append(
            {
                "id": item.get("id", f"q_{idx}"),
                "topic": item.get("topic", "general"),
                "question": q,
                "ground_truth": gt,
                "response": resp.answer_md,
                "retrieved_contexts": contexts,
                "model_used": resp.model_used,
                "mode": resp.retrieval_trace.mode if resp.retrieval_trace else "standard",
                "latency_ms": elapsed_ms,
                "citation_count": total_cites,
                "citation_verified_rate": cite_rate,
                "python_executed": bool(resp.python_check and resp.python_check.executed),
                "python_matched": resp.python_check.matches_expected if resp.python_check else None,
                "usage": resp.usage.model_dump() if resp.usage else None,
            }
        )
    return records


def _run_ragas_scoring(
    records: list[dict[str, Any]],
    judge_model: str | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.metrics import ContextPrecision, ContextRecall, Faithfulness, ResponseRelevancy

    samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=r["response"],
            retrieved_contexts=r["retrieved_contexts"],
            reference=r["ground_truth"],
        )
        for r in records
    ]
    dataset = EvaluationDataset(samples=samples)
    judge_llm, judge_name = _build_ragas_judge_llm(judge_model)
    embeddings = _build_voyage_ragas_embeddings()

    print(f"Running Ragas evaluation with judge={judge_name} + Voyage embeddings...")
    result = evaluate(
        dataset=dataset,
        metrics=[
            Faithfulness(llm=judge_llm),
            ContextRecall(llm=judge_llm),
            ContextPrecision(llm=judge_llm),
            ResponseRelevancy(llm=judge_llm, embeddings=embeddings),
        ],
    )
    df = result.to_pandas()
    summary: dict[str, float] = {}
    for col in ("faithfulness", "context_recall", "context_precision", "answer_relevancy"):
        if col in df.columns:
            vals = [float(v) for v in df[col].dropna().tolist()]
            if vals:
                summary[col] = round(statistics.mean(vals), 4)

    per_row: list[dict[str, Any]] = []
    for rec, (_, row) in zip(records, df.iterrows()):
        scores = {}
        for col in ("faithfulness", "context_recall", "context_precision", "answer_relevancy"):
            if col in df.columns and row[col] == row[col]:  # not NaN
                scores[col] = round(float(row[col]), 4)
        per_row.append({**rec, "ragas_scores": scores})
    return summary, per_row


def _write_report(
    records: list[dict[str, Any]],
    ragas_summary: dict[str, float],
    out_dir: Path,
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"ragas_eval_{ts}.json"
    md_path = out_dir / f"ragas_eval_{ts}.md"

    latencies = [r["latency_ms"] for r in records]
    cite_rates = [r["citation_verified_rate"] for r in records if r["citation_verified_rate"] is not None]
    total_tokens = sum((r.get("usage") or {}).get("total_tokens", 0) for r in records)

    payload = {
        "timestamp": ts,
        "count": len(records),
        "ragas_summary": ragas_summary,
        "system_metrics": {
            "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0,
            "avg_citation_verified_rate": round(statistics.mean(cite_rates), 4) if cite_rates else None,
            "total_tokens": total_tokens,
        },
        "items": records,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# RAG-Notebook Ragas Evaluation Report ({ts})",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Score |",
        "| :--- | :---: |",
        f"| Samples Evaluated | {len(records)} |",
        f"| Avg Latency | {payload['system_metrics']['avg_latency_ms']} ms |",
        f"| Total Tokens | {total_tokens:,} |",
    ]
    if payload["system_metrics"]["avg_citation_verified_rate"] is not None:
        lines.append(
            f"| Citation Verified Rate | {payload['system_metrics']['avg_citation_verified_rate'] * 100:.1f}% |"
        )
    for k, v in ragas_summary.items():
        lines.append(f"| Ragas `{k}` | {v:.4f} |")

    lines.extend(["", "## Per-Question Breakdown", "", "| ID | Topic | Mode | Latency | Citations | Ragas Scores |", "| :--- | :--- | :---: | :---: | :---: | :--- |"])
    for r in records:
        rs = ", ".join(f"{k}={v:.2f}" for k, v in (r.get("ragas_scores") or {}).items()) or "-"
        cr = f"{r['citation_count']} ({r['citation_verified_rate'] * 100:.0f}%)" if r["citation_verified_rate"] is not None else "0"
        lines.append(f"| {r['id']} | {r['topic']} | {r['mode']} | {r['latency_ms']}ms | {cr} | {rs} |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path, json_path


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ragas evaluation harness on RAG-Notebook")
    parser.add_argument(
        "--dataset",
        default=str(BACKEND_ROOT / "eval" / "golden_dataset.example.json"),
        help="Path to JSON evaluation dataset",
    )
    parser.add_argument("--model", default=None, help="Override main LLM model ID")
    parser.add_argument("--judge-model", default=None, help="Override Ragas Judge LLM model ID")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only first N items (0 = all)")
    parser.add_argument("--cross-check", action="store_true", help="Also run cross-model audit")
    parser.add_argument("--no-ragas", action="store_true", help="Skip Ragas scoring (system metrics only)")
    args = parser.parse_args()

    ds_path = Path(args.dataset)
    items = json.loads(ds_path.read_text(encoding="utf-8"))
    if args.limit > 0:
        items = items[: args.limit]

    records = await _collect_samples(
        items,
        model_override=args.model,
        enable_cross_check=args.cross_check,
    )

    ragas_summary: dict[str, float] = {}
    if not args.no_ragas:
        try:
            ragas_summary, records = _run_ragas_scoring(records, judge_model=args.judge_model)
        except ImportError:
            print(
                "[WARN] `ragas`가 설치되어 있지 않습니다. 평가 실행 전 `pip install -e '.[eval]'`를 실행하세요.\n"
                "       (시스템 지표 리포트만 우선 저장합니다.)"
            )

    md_path, json_path = _write_report(records, ragas_summary, BACKEND_ROOT / "eval" / "results")
    print(f"\n[DONE] Report saved:\n  - Markdown: {md_path}\n  - JSON:     {json_path}")


if __name__ == "__main__":
    asyncio.run(main())
