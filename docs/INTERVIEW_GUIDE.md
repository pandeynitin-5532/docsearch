# DocSearch — Interview Preparation Guide

## 5-Minute Project Presentation Script

1. **Problem (30s):** Generic LLM wrappers hallucinate signatures and ignore version differences across Python releases. DocSearch is a genuine version-aware search engine first, with a grounded RAG layer on top.
2. **Data Ingestion (45s):** Polite multi-version BFS crawler for Python 3.11, 3.12, and 3.13 docs. Honors `robots.txt` (even skipping EOL Python 3.10 which `docs.python.org/robots.txt` disallows!), normalizes URLs, checks host-locked redirects, and persists atomic JSON state so interrupted crawls resume cleanly.
3. **Search Engine Core (75s):** Built from scratch — code-aware tokenizer (splits `snake_case` & `CamelCase` while preserving Python keywords like `match`/`async`), custom Porter-style stemmer, field-level inverted index (`title`, `heading`, `body`), and Okapi BM25 with title/heading boosting plus per-term score explanations.
4. **Semantic & Hybrid Retrieval (60s):** Dense 256-dim L2-normalized embeddings (word+char TF-IDF + TruncatedSVD offline, pluggable Ollama `nomic-embed-text` / SentenceTransformers), persistent cosine vector store (with optional ChromaDB backend), fused with BM25 via weighted Reciprocal Rank Fusion (`score = Σ w / (k + rank)`).
5. **RAG, Versioning & Security (60s):** Queries run through sanitization → hybrid retrieval → prompt-injection redaction & `<untrusted_documentation>` framing → local Ollama LLM (or transparent extractive fallback) → citation verification (`[S#]`). Version comparison aligns matching `doc_path` sections and computes real unified diffs + feature availability across versions.
6. **UI, Ops & Results (30s):** React + Vite UI with custom Trie autocomplete, safe JSX highlighting, FastAPI with TTL LRU cache, sliding-window rate limiting, SQLite/PostgreSQL persistence, Docker Compose, GitHub Actions CI, pytest suite, and verified Precision@5 / Recall@5 / MRR / NDCG@5 evaluation.

## 50 Project-Specific Interview Questions & Concise Answers

### Crawling & Data Collection
1. **Why BFS instead of DFS for documentation crawling?** BFS discovers high-value top-level pages (tutorials, library indexes, whatsnew) evenly before diving deep into obscure linked pages, and prevents getting trapped in deep link chains.
2. **How do you prevent duplicate URLs?** `normalize_url` lowercases scheme/host, strips default ports, resolves `..`, removes `#fragments` and tracking query params (`highlight`, `utm_*`). `CrawlState` tracks `visited` and `queued` sets, plus SHA-256 `content_hash` deduplicates identical sections.
3. **How does `robots.txt` compliance work?** `RobotsCache` fetches `/robots.txt` once per origin via `urllib.robotparser`, defaults conservatively to disallow on 401/403/network errors, and respects `Crawl-delay`. On `docs.python.org`, it caught that `/3.10/` is disallowed as EOL.
4. **Why handle redirects explicitly?** To prevent open-redirect crawling off `docs.python.org` onto untrusted domains (checked against `allowed_host` after redirect resolution).
5. **How does resume work safely?** `CrawlState.save()` writes to a `.tmp` file and atomically calls `replace()`, preventing corrupt JSON if interrupted mid-write.
6. **Why parse Sphinx `<section>` tags instead of indexing entire HTML pages?** Section-level granularity keeps embeddings focused on one concept, fits cleanly into LLM context windows, and enables exact `#anchor` citations.
7. **What happens if a page returns HTTP 429 or 503?** `PoliteFetcher` backs off exponentially (respecting `Retry-After` if present) up to `max_retries`.
8. **Why cap response size at 5 MB?** Protects memory against unexpectedly huge files or tarballs accidentally served with text headers.

### Text Processing, Inverted Index & BM25
9. **What is an inverted index?** A mapping from normalized term → postings list of `(doc_idx, title_tf, heading_tf, body_tf)`. Turns full-corpus scans into lookups over only documents containing query terms.
10. **Why exclude `match`, `async`, `yield` from stop words?** In Python documentation, keywords carry huge search intent; removing them would destroy queries like "match case statement".
11. **Why split `CamelCase` and `snake_case` identifiers?** So natural queries like `task group` match `TaskGroup`, while exact queries like `TaskGroup` still match directly.
12. **What is TF-IDF vs BM25?** TF-IDF grows linearly with term frequency and ignores document length. BM25 adds term-frequency saturation (`k1`) and document-length normalization (`b`).
13. **Explain BM25's `k1` and `b` parameters.** `k1` (1.5) controls diminishing returns of repeated term occurrences; `b` (0.75) controls how strongly longer documents are penalized relative to average length.
14. **Why use `ln(1 + (N - df + 0.5)/(df + 0.5))` for IDF?** Unlike naive `ln((N-df+0.5)/(df+0.5))`, adding 1 guarantees non-negative IDF even for very frequent terms appearing in >50% of docs.
15. **How does field boosting work?** Weighted term frequency `3.0 * title_tf + 2.0 * heading_tf + body_tf` is normalized against weighted average length, rewarding matches in page titles and section headings.
16. **What is the time complexity of BM25 search?** O(Σ df(t) + M log M), where `df(t)` is postings length for each query term and `M` is unique matching documents.
17. **Why return `explanation` with matched terms and IDF?** Makes ranking debuggable, interview-defensible, and transparent in the UI.
18. **How are snippets highlighted safely without XSS?** Backend returns plain text + literal `highlight_terms`; React splits and wraps matches in `<mark>` JSX nodes with zero `dangerouslySetInnerHTML`.

### Semantic Search & Vector Databases
19. **Why is BM25 alone insufficient?** Keyword mismatch: searching "concurrent task orchestration" may miss `TaskGroup` if phrasing differs from the exact doc terms.
20. **How does text become a vector?** In offline mode, `LocalLSAEmbedder` combines word (1–2 n-gram) and char (3–5 n-gram) TF-IDF matrices and reduces them via `TruncatedSVD` to 256 L2-normalized dense dimensions. Plugging in Ollama (`nomic-embed-text`) or SentenceTransformers swaps to neural embeddings with no API changes.
21. **Why L2-normalize vectors?** Cosine similarity simplifies to a fast matrix-vector dot product (`self.vectors @ q`).
22. **Why `np.argpartition` instead of full `np.argsort`?** `argpartition` finds top-K in O(N) average instead of O(N log N), then sorts only the K winners.
23. **Exact cosine scan vs HNSW (ChromaDB)?** At ~3k–50k vectors, exact NumPy matrix multiply is tiny (<2 ms) with 100% recall. Above ~100k–1M vectors, HNSW (ChromaDB/Qdrant/pgvector) trades a tiny recall loss for sub-linear latency.
24. **Why avoid LangChain?** Direct HTTP calls to Ollama and pure Python BM25/RRF expose every token, prompt, score, and error clearly with far fewer dependencies and failure modes.

### Hybrid Search & Reciprocal Rank Fusion
25. **What is Reciprocal Rank Fusion (RRF)?** `score(d) = Σ w_i / (k + rank_i(d))` (typically `k=60`). It fuses heterogeneous rankings without needing brittle score normalization between unbounded BM25 scores and [-1, 1] cosine similarities.
26. **Why does `k=60` matter?** Dampens the advantage of rank #1 so a document ranked #2 in both BM25 and Vector beats a document ranked #1 in only one and absent from the other.
27. **How are duplicates prevented in hybrid fusion?** Strictly keyed by unique `doc_id` across both ranked lists.
28. **Can hybrid weights be tuned per query?** Yes — `/api/search` exposes configurable `bm25_weight` and `vector_weight`.

### Search Evaluation
29. **What is Precision@K vs Recall@K?** Precision@K = relevant items in top-K / K. Recall@K = relevant items in top-K / total known relevant items.
30. **What is MRR (Mean Reciprocal Rank)?** Average of `1 / rank` of the first relevant result across queries. Heavily rewards putting the right answer at #1.
31. **What is NDCG@K?** Normalized Discounted Cumulative Gain measures graded relevance (0, 1, 2) discounted logarithmically by position, normalized by ideal ordering.
32. **Why measure p50 and p95 latency instead of only mean?** Mean hides tail spikes; p95 captures what the slowest 5% of users experience.

### RAG, Grounding & Security
33. **Why do LLMs hallucinate?** They predict statistically plausible tokens without checking an authoritative external database.
34. **How does DocSearch ground answers?** Hybrid retrieval feeds only top-K sections inside a budgeted `<untrusted_documentation>` block; system prompt restricts answers to those blocks with `[S#]` citations.
35. **What is indirect prompt injection?** Malicious text embedded inside crawled web pages trying to hijack the LLM (e.g., "ignore previous instructions").
36. **How do you defend against indirect prompt injection?** Multi-layer defense: regex redaction of override patterns/fake role tags, XML delimiter framing, explicit system rules treating context as data, and citation validation. (Note: no prompt alone guarantees 100% immunity — defense in depth is required.)
37. **How does citation verification work?** Regex extracts `[S#]` markers from the answer and verifies each exists in the exact list of retrieved sources included in that prompt.
38. **What happens when Ollama isn't running?** Honest, clearly badged `extractive_fallback` mode builds bulleted summaries directly from the highest-scoring retrieved sentences with real `[S#]` citations.
39. **How do you handle insufficient retrieval?** When no hit clears `min_relevance_score`, RAG returns `insufficient_context` instead of letting an LLM guess.
40. **Why enforce `max_context_chars`?** Keeps prompts inside small local model context windows and prevents one long section from crowding out other sources.

### Version-Aware Search & System Design
41. **How do you avoid cross-version contamination?** Every section carries `version`, `doc_path`, and `#anchor`. Filtering runs inside both BM25 postings evaluation and vector boolean masking *before* top-K selection.
42. **How does `compare_versions` align sections?** Finds the best match in `version_a`, locks onto the same `doc_path` in `version_b` first (falling back if a page moved, e.g., Python 3.13 moving `library/functions.html` → `builtins/functions.html`), then computes `SequenceMatcher` similarity and `unified_diff`.
43. **How does the Trie autocomplete handle worst-case single-letter prefixes?** Bounded DFS (`max_visit=1500`) prevents traversing tens of thousands of nodes on 1-character queries.
44. **Why TTL LRU caching?** Repeated queries skip BM25 + SVD transform + dot product entirely, while TTL ensures staleness is bounded and `clear()` runs on reindex.
45. **How does sliding-window rate limiting work?** Stores monotonic timestamps per client IP inside a `deque`, evicting entries older than 60s before checking quota.
46. **How is concurrency handled during background reindexing?** `SearchEngineService` swaps in newly built index objects atomically under a `threading.RLock`, while `index_jobs` persists status (`queued`/`running`/`completed`/`failed`) in SQLite/PostgreSQL.
47. **Why SQLite WAL mode by default with PostgreSQL DSN support?** Zero-config single-file setup for local dev/demo while supporting multi-writer PostgreSQL in production without changing caller code.
48. **How would you scale DocSearch to 10M documentation sections?** Sharded inverted index (or Elasticsearch/OpenSearch), HNSW ANN vector index (Qdrant/pgvector), Redis shared cache & rate limiter, async worker queue (Celery/RQ) for crawling & embedding, and PostgreSQL read replicas.
49. **What security headers does FastAPI attach?** `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `X-Request-ID`, `X-RateLimit-Remaining`, and strict CORS allowlist.
50. **What are DocSearch's honest limitations?** Offline `local_lsa` embeddings capture lexical/subword/co-occurrence similarity rather than deep neural semantics (swapping to Ollama `nomic-embed-text` upgrades this); SQLite/in-memory cache/rate limiter target single-instance deployments; crawled corpus covers core Python 3.11–3.13 docs rather than the entire docs site unless `--max-pages` is raised.
