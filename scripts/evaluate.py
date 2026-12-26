#!/usr/bin/env python3
"""CLI script to evaluate BM25, Vector Search, Hybrid RRF, and RAG citation accuracy (Stages 3, 5, 6)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docsearch.api.service import SearchEngineService
from docsearch.config import get_settings
from docsearch.evaluation.runner import evaluate_retriever, write_evaluation_report
from docsearch.logging_utils import configure_logging


def evaluate_rag_set(service: SearchEngineService, rag_path: Path) -> dict:
    """Evaluate grounded RAG citation integrity on verified Q&A set."""
    if not rag_path.exists():
        return {}
    cases = json.loads(rag_path.read_text(encoding="utf-8"))
    passed = 0
    citation_valid_count = 0
    total_cases = len(cases)
    details = []
    for case in cases:
        res = service.ask(
            question=case["question"],
            version=case.get("version", "all"),
            use_llm=False,  # Deterministic grounded evaluation
        )
        ans_low = res["answer"].lower()
        cites = res.get("citations", [])
        cited_paths = " ".join(c.get("doc_path", "").lower() for c in cites)
        expected_docs = [d.lower() for d in case.get("expected_doc_paths", [])]
        expected_terms = [t.lower() for t in case.get("expected_terms", [])]

        doc_hit = any(d in cited_paths for d in expected_docs) if expected_docs else True
        term_hit = any(t in ans_low for t in expected_terms) if expected_terms else True
        valid_cites = len(res.get("invalid_citation_markers", [])) == 0 and len(cites) > 0
        ok = doc_hit and valid_cites

        if ok:
            passed += 1
        if valid_cites:
            citation_valid_count += 1

        details.append(
            {
                "id": case.get("id"),
                "question": case["question"],
                "mode": res["mode"],
                "doc_hit": doc_hit,
                "term_hit": term_hit,
                "valid_citations": valid_cites,
                "citations_count": len(cites),
                "latency_ms": res["latency_ms"],
                "passed": ok,
            }
        )

    return {
        "total_cases": total_cases,
        "retrieval_grounded_pass_rate": round(passed / max(1, total_cases), 4),
        "citation_integrity_rate": round(citation_valid_count / max(1, total_cases), 4),
        "details": details,
    }


def main() -> None:
    settings = get_settings()
    configure_logging("WARNING")

    parser = argparse.ArgumentParser(description="Evaluate DocSearch retrieval & RAG pipelines.")
    parser.add_argument("--k", type=int, default=5, help="Top-K cutoff for metrics")
    parser.add_argument(
        "--queries",
        default=str(settings.eval_dir / "queries.json"),
        help="Path to manually verified queries.json",
    )
    parser.add_argument(
        "--rag-eval",
        default=str(settings.eval_dir / "rag_eval.json"),
        help="Path to rag_eval.json",
    )
    args = parser.parse_args()

    queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))
    service = SearchEngineService(settings)

    def bm25_fn(q: str, top_k: int, ver: str | None) -> list[dict]:
        return [r.to_dict() for r in service.bm25.search(q, top_k=top_k, version=ver)]

    def vec_fn(q: str, top_k: int, ver: str | None) -> list[dict]:
        vec = service.embedder.embed([q])[0]
        return [r.to_dict() for r in service.vector_store.search(vec, q, top_k=top_k, version=ver)]

    def hybrid_fn(q: str, top_k: int, ver: str | None) -> list[dict]:
        return [r.to_dict() for r in service.hybrid.search(q, top_k=top_k, version=ver)]

    bm25_res = evaluate_retriever("BM25 (Custom)", queries, bm25_fn, k=args.k)
    vec_res = evaluate_retriever(f"Vector ({service.embedder.provider_name})", queries, vec_fn, k=args.k)
    hybrid_res = evaluate_retriever("Hybrid (RRF)", queries, hybrid_fn, k=args.k)

    summaries = [bm25_res, vec_res, hybrid_res]
    json_path, md_path = write_evaluation_report(
        summaries,
        settings.reports_dir,
        k=args.k,
        extra_info={
            "indexed_docs": service.index.total_docs,
            "vocab_size": service.index.vocab_size,
            "versions": ",".join(sorted(service.index.versions)),
            "embedding_provider": service.embedder.provider_name,
        },
    )

    rag_summary = evaluate_rag_set(service, Path(args.rag_eval))
    if rag_summary:
        rag_out = settings.reports_dir / "rag_eval_latest.json"
        rag_out.write_text(json.dumps(rag_summary, indent=2), encoding="utf-8")

    print(f"\nSaved evaluation report:\n- {json_path}\n- {md_path}\n")
    print(f"{'Retriever':<24} {'P@'+str(args.k):>7} {'R@'+str(args.k):>7} {'MRR':>7} {'NDCG@'+str(args.k):>8} {'p50 ms':>8} {'p95 ms':>8}")
    print("-" * 78)
    for row in summaries:
        print(
            f"{row['retriever']:<24} "
            f"{row[f'precision_at_{args.k}']:>7.4f} "
            f"{row[f'recall_at_{args.k}']:>7.4f} "
            f"{row['mrr']:>7.4f} "
            f"{row[f'ndcg_at_{args.k}']:>8.4f} "
            f"{row['p50_latency_ms']:>8.2f} "
            f"{row['p95_latency_ms']:>8.2f}"
        )
    if rag_summary:
        print(
            f"\nRAG Grounded Eval ({rag_summary['total_cases']} cases): "
            f"pass_rate={rag_summary['retrieval_grounded_pass_rate']:.4f}, "
            f"citation_integrity={rag_summary['citation_integrity_rate']:.4f}"
        )


if __name__ == "__main__":
    main()
