# DocSearch — System Architecture & Design

## High-Level Architecture

DocSearch separates offline ingestion from online query serving so every user search stays fast, predictable, and traceable.

```text
OFFLINE PIPELINE (scripts/crawl.py -> scripts/build_index.py)
-------------------------------------------------------------
https://docs.python.org/{3.11, 3.12, 3.13}/
        │  robots.txt check + rate limit + retries + host-locked redirects
        ▼
  DocCrawler (BFS Queue + CrawlState resume checkpoint)
        │  BeautifulSoup HTML section parser (titles, headings, code, metadata)
        ▼
  data/processed/docs_{version}.jsonl
        │
        ├────────────────────────────┬─────────────────────────────┐
        ▼                            ▼                             ▼
  InvertedIndex (BM25)        Embedder + VectorStore        AutocompleteTrie
  (custom postings lists)     (word+char SVD / Ollama)      (prefix tree)
  data/index/bm25_index.json  data/index/vector_store.npz   data/index/trie.json


ONLINE PIPELINE (FastAPI + React Frontend)
------------------------------------------
React UI (Vite) ──► FastAPI (/api/*)
                      ├── SlidingWindowRateLimiter + Security Headers + Request IDs
                      ├── TTLLRUCache (bounded, thread-safe)
                      ├── SearchEngineService
                      │     ├── BM25Retriever (from scratch, title/heading boosted)
                      │     ├── VectorStore (exact cosine similarity / ChromaDB)
                      │     ├── HybridRetriever (Reciprocal Rank Fusion)
                      │     ├── RAGPipeline (prompt-injection sanitizer -> context budget -> Ollama / extractive fallback -> citation verifier)
                      │     ├── Versioning (intent detector, side-by-side unified diff, availability matrix)
                      │     └── AutocompleteTrie
                      └── DocSearchDatabase (SQLite WAL default / PostgreSQL DSN ready)
```

## Database Schema

Stored in `data/docsearch.db` (or PostgreSQL when `DATABASE_URL` uses `postgresql://`):

- **`search_history`**: `id` (PK), `query`, `mode`, `version`, `category`, `result_count`, `latency_ms`, `created_at`
- **`index_jobs`**: `id` (PK), `status`, `message`, `started_at`, `finished_at`, `docs_indexed`
- **`saved_comparisons`**: `id` (PK), `query`, `version_a`, `version_b`, `status`, `similarity_ratio`, `created_at`

## Key Algorithms & Complexity

| Component | Algorithm | Time Complexity | Space Complexity |
|---|---|---|---|
| Web Crawler | BFS queue + hash-set dedup | O(V + E) | O(V) visited + queue |
| Inverted Index Build | Single-pass tokenize + postings append | O(T) total tokens | O(T) postings entries |
| BM25 Search | Postings scan over query terms + top-K sort | O(Σ df(t) + M log M) | O(M) matched docs |
| Vector Search | Exact matrix-vector cosine dot product + `argpartition` | O(N · d) | O(N · d) float32 |
| Hybrid RRF | Hash-map rank fusion + sort | O(K₁ + K₂ + U log U) | O(U) unique candidates |
| Trie Autocomplete | Prefix walk + bounded DFS | O(L + visited) | O(total chars) |
| Version Diff | `difflib.SequenceMatcher` + `unified_diff` | O(A · B) worst-case (bounded section cap) | O(A + B) |

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/health` | Service status, index size, Ollama reachability, cache stats |
| `GET` | `/api/meta` | Available Python versions, categories, corpus stats |
| `POST` | `/api/search` | Hybrid, BM25, or Vector search with filters & score breakdown |
| `GET` | `/api/autocomplete?q=&limit=` | Trie prefix suggestions |
| `POST` | `/api/rag` | Grounded RAG answer with verified `[S#]` citations |
| `POST` | `/api/compare` | Side-by-side comparison & unified diff between 2 Python versions |
| `POST` | `/api/availability` | Feature availability check across all indexed Python versions |
| `GET` / `DELETE` | `/api/history` | Read or clear persistent search history |
| `GET` | `/api/metrics` | Live index/cache stats & latest evaluation report |
| `POST` | `/api/reindex` | Start asynchronous background index rebuild |
| `GET` | `/api/jobs/{job_id}` | Check background index job status |

## Security Controls

1. **Indirect Prompt Injection Defense** (`rag/security.py`): Redacts instruction-override tags/patterns inside crawled documentation and wraps untrusted text in explicit `<untrusted_documentation>` delimiters with strict system instructions.
2. **Citation Grounding & Verification** (`rag/citations.py`): Cross-checks every `[S#]` marker against retrieved source IDs and flags any fabricated marker.
3. **XSS Prevention**: React frontend renders all highlighted snippets, citations, and code blocks as safe JSX nodes (zero `dangerouslySetInnerHTML`).
4. **Crawler Hygiene**: Enforces `robots.txt` (including EOL version disallows like `/3.10/`), host-locked redirects, response byte cap (5 MB), and rate limiting.
5. **API Hardening**: Pydantic v2 strict validation, sliding-window rate limiter, bounded TTL cache, security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`), and parameterized SQL queries.
