# DocSearch — Retrieval Evaluation Report

- **Generated (UTC):** `2026-12-26T06:50:09.852619+00:00`
- **Queries Evaluated:** `55`
- **Cutoff K:** `5`
- **indexed_docs:** `2893`
- **vocab_size:** `12018`
- **versions:** `3.11,3.12,3.13`
- **embedding_provider:** `local_lsa`

## Comparison Table

| Retriever | Precision@5 | Recall@5 | MRR | NDCG@5 | Avg Latency (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 (Custom) | 0.2400 | 0.9818 | 0.9152 | 0.8847 | 6.77 | 6.27 | 10.86 |
| Vector (local_lsa) | 0.2364 | 0.9727 | 0.9273 | 0.8576 | 29.92 | 25.78 | 30.45 |
| Hybrid (RRF) | 0.2400 | 0.9818 | 0.9333 | 0.8689 | 48.28 | 47.69 | 55.81 |

## Sample Missed Queries (MRR = 0)

### BM25 (Custom)
- None (every query found at least one expected document).

### Vector (local_lsa)
- None (every query found at least one expected document).

### Hybrid (RRF)
- None (every query found at least one expected document).
