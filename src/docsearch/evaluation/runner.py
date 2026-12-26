"""Search evaluation runner comparing BM25, Vector Search, and Hybrid RRF."""

from __future__ import annotations

import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from docsearch.evaluation.metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def _matches_expected(
    result: dict[str, Any],
    expected_doc_paths: list[str],
    expected_heading_keywords: list[str],
) -> int:
    """Graded relevance:
    - 2 if both doc_path matches and heading/text matches expected section keywords
    - 1 if doc_path matches expected relevant page
    - 0 otherwise
    """
    doc_path = str(result.get("doc_path", "")).lower()
    heading = str(result.get("heading", "")).lower()
    page_title = str(result.get("page_title", "")).lower()
    snippet = str(result.get("snippet", "")).lower()

    path_match = any(doc_path == p.lower() or doc_path.endswith(p.lower()) for p in expected_doc_paths)
    if not path_match:
        return 0

    if not expected_heading_keywords:
        return 2

    sec_blob = f"{heading} {page_title}"
    kw_match = any(kw.lower() in sec_blob for kw in expected_heading_keywords)
    if kw_match:
        return 2
    if any(kw.lower() in snippet for kw in expected_heading_keywords):
        return 1
    return 1


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def evaluate_retriever(
    name: str,
    queries: list[dict[str, Any]],
    search_fn: Callable[[str, int, str | None], list[dict[str, Any]]],
    k: int = 5,
) -> dict[str, Any]:
    """Run all evaluation queries against one retriever and return exact measured metrics."""
    precisions: list[float] = []
    recalls: list[float] = []
    rrs: list[float] = []
    ndcgs: list[float] = []
    latencies_ms: list[float] = []
    per_query: list[dict[str, Any]] = []

    for q in queries:
        query_text = str(q["query"])
        version = q.get("version") or None
        expected_docs = list(q.get("expected_doc_paths", []))
        expected_kws = list(q.get("expected_section_keywords", []))

        t0 = time.perf_counter()
        results = search_fn(query_text, max(k, 10), version)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        # Deduplicate doc_paths inside relevance scoring when multiple versions are present
        rels: list[int] = []
        seen_paths: set[str] = set()
        top_preview: list[dict[str, Any]] = []

        for r in results:
            path = str(r.get("doc_path", "")).lower()
            ver = str(r.get("version", ""))
            rel = _matches_expected(r, expected_docs, expected_kws)
            # Only count the first occurrence of each doc_path when measuring page-level recall/precision
            dedup_key = path if version else f"{path}::{ver}"
            if dedup_key in seen_paths:
                # Still include in preview if top-k
                if len(top_preview) < k:
                    top_preview.append(
                        {
                            "version": ver,
                            "doc_path": r.get("doc_path"),
                            "heading": r.get("heading"),
                            "score": r.get("score"),
                            "rel": rel,
                        }
                    )
                continue
            seen_paths.add(dedup_key)
            rels.append(rel)
            if len(top_preview) < k:
                top_preview.append(
                    {
                        "version": ver,
                        "doc_path": r.get("doc_path"),
                        "heading": r.get("heading"),
                        "score": r.get("score"),
                        "rel": rel,
                    }
                )

        # Ideal: up to len(expected_docs) perfect grade-2 matches
        total_rel_docs = max(1, len(expected_docs))
        ideal = [2] * min(k, total_rel_docs)

        # For Precision@K, measure fraction of top-K distinct results matching expected docs
        p_k = precision_at_k(rels, k)
        r_k = recall_at_k(rels, total_rel_docs, k)
        rr = reciprocal_rank(rels)
        ndcg = ndcg_at_k(rels, ideal, k)

        precisions.append(p_k)
        recalls.append(r_k)
        rrs.append(rr)
        ndcgs.append(ndcg)
        per_query.append(
            {
                "id": q.get("id"),
                "query": query_text,
                "version": version or "all",
                "precision_at_k": round(p_k, 4),
                "recall_at_k": round(r_k, 4),
                "reciprocal_rank": round(rr, 4),
                "ndcg_at_k": round(ndcg, 4),
                "latency_ms": round(elapsed_ms, 2),
                "top_results": top_preview,
            }
        )

    return {
        "retriever": name,
        "query_count": len(queries),
        "k": k,
        f"precision_at_{k}": round(statistics.mean(precisions), 4) if precisions else 0.0,
        f"recall_at_{k}": round(statistics.mean(recalls), 4) if recalls else 0.0,
        "mrr": round(statistics.mean(rrs), 4) if rrs else 0.0,
        f"ndcg_at_{k}": round(statistics.mean(ndcgs), 4) if ndcgs else 0.0,
        "avg_latency_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
        "p50_latency_ms": round(_percentile(latencies_ms, 50), 2),
        "p95_latency_ms": round(_percentile(latencies_ms, 95), 2),
        "per_query": per_query,
    }


def write_evaluation_report(
    summaries: list[dict[str, Any]],
    reports_dir: Path,
    k: int = 5,
    extra_info: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Save JSON and Markdown comparison tables with real measured metrics."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()

    json_payload = {
        "generated_at": generated_at,
        "k": k,
        "meta": extra_info or {},
        "results": summaries,
    }
    json_path = reports_dir / "search_eval_latest.json"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    md_lines = [
        "# DocSearch — Retrieval Evaluation Report",
        "",
        f"- **Generated (UTC):** `{generated_at}`",
        f"- **Queries Evaluated:** `{summaries[0]['query_count'] if summaries else 0}`",
        f"- **Cutoff K:** `{k}`",
    ]
    if extra_info:
        for key, val in extra_info.items():
            md_lines.append(f"- **{key}:** `{val}`")

    md_lines.extend(
        [
            "",
            "## Comparison Table",
            "",
            f"| Retriever | Precision@{k} | Recall@{k} | MRR | NDCG@{k} | Avg Latency (ms) | p50 (ms) | p95 (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in summaries:
        md_lines.append(
            f"| {row['retriever']} "
            f"| {row[f'precision_at_{k}']:.4f} "
            f"| {row[f'recall_at_{k}']:.4f} "
            f"| {row['mrr']:.4f} "
            f"| {row[f'ndcg_at_{k}']:.4f} "
            f"| {row['avg_latency_ms']:.2f} "
            f"| {row['p50_latency_ms']:.2f} "
            f"| {row['p95_latency_ms']:.2f} |"
        )

    md_lines.extend(["", "## Sample Missed Queries (MRR = 0)", ""])
    for row in summaries:
        misses = [q for q in row["per_query"] if q["reciprocal_rank"] == 0.0][:5]
        md_lines.append(f"### {row['retriever']}")
        if not misses:
            md_lines.append("- None (every query found at least one expected document).")
        else:
            for miss in misses:
                md_lines.append(f"- `{miss['query']}` (version={miss['version']})")
        md_lines.append("")

    md_path = reports_dir / "search_eval_latest.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return json_path, md_path
