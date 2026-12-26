#!/usr/bin/env python3
"""Performance and concurrency benchmark script (Stage 12)."""

from __future__ import annotations

import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docsearch.api.service import SearchEngineService
from docsearch.config import get_settings
from docsearch.evaluation.runner import _percentile
from docsearch.logging_utils import configure_logging

BENCH_QUERIES = [
    "pattern matching match case",
    "asyncio TaskGroup",
    "exception groups except*",
    "tomllib parse TOML",
    "pathlib Path read_text",
    "dataclasses field default_factory",
    "functools lru_cache",
    "itertools groupby",
    "dictionary comprehension",
    "sqlite3 parameterized query",
    "regular expression compile",
    "concurrent futures ThreadPoolExecutor",
    "context manager with statement",
    "enum StrEnum",
    "type alias generic syntax",
]


def _run_mode(service: SearchEngineService, mode: str, rounds: int = 3) -> dict:
    service.cache.clear()
    latencies: list[float] = []
    for _ in range(rounds):
        for q in BENCH_QUERIES:
            t0 = time.perf_counter()
            service.search(q, mode=mode, top_k=10, record_history=False)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            service.cache.clear()  # Force cold search measurement
    return {
        "mode": mode,
        "requests": len(latencies),
        "avg_ms": round(statistics.mean(latencies), 2),
        "p50_ms": round(_percentile(latencies, 50), 2),
        "p95_ms": round(_percentile(latencies, 95), 2),
        "max_ms": round(max(latencies), 2),
    }


def _run_concurrent(service: SearchEngineService, workers: int = 8, total_requests: int = 64) -> dict:
    service.cache.clear()
    t_start = time.perf_counter()
    latencies: list[float] = []

    def task(idx: int) -> float:
        q = BENCH_QUERIES[idx % len(BENCH_QUERIES)]
        t0 = time.perf_counter()
        service.search(q, mode="hybrid", top_k=10, record_history=False)
        return (time.perf_counter() - t0) * 1000.0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        latencies = list(ex.map(task, range(total_requests)))

    elapsed_sec = time.perf_counter() - t_start
    return {
        "workers": workers,
        "total_requests": total_requests,
        "wall_time_sec": round(elapsed_sec, 3),
        "throughput_rps": round(total_requests / max(elapsed_sec, 1e-6), 2),
        "p50_ms": round(_percentile(latencies, 50), 2),
        "p95_ms": round(_percentile(latencies, 95), 2),
        "cache_stats": service.cache.stats(),
    }


def main() -> None:
    settings = get_settings()
    configure_logging("WARNING")
    service = SearchEngineService(settings)

    cold_modes = [
        _run_mode(service, "bm25", rounds=3),
        _run_mode(service, "vector", rounds=3),
        _run_mode(service, "hybrid", rounds=3),
    ]
    concurrent_hybrid = _run_concurrent(service, workers=8, total_requests=64)

    # Measure autocomplete Trie speed
    prefixes = ["pa", "as", "da", "di", "ex", "fu", "it", "js", "li", "re", "sq", "to", "ty", "un", "wi"]
    ac_latencies: list[float] = []
    for _ in range(10):
        for p in prefixes:
            t0 = time.perf_counter()
            service.suggest(p, limit=8)
            ac_latencies.append((time.perf_counter() - t0) * 1000.0)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "index_stats": service.index.stats(),
        "build_stats": service.build_stats,
        "cold_search_latency": cold_modes,
        "concurrent_hybrid_8_workers": concurrent_hybrid,
        "autocomplete_trie": {
            "queries": len(ac_latencies),
            "avg_ms": round(statistics.mean(ac_latencies), 4),
            "p95_ms": round(_percentile(ac_latencies, 95), 4),
        },
    }

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    out = settings.reports_dir / "benchmark_latest.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
