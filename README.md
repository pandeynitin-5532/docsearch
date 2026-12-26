# DocSearch — Version-Aware AI Search Engine for Python Documentation

**DocSearch** is a full-stack, version-aware documentation search engine and Retrieval-Augmented Generation (RAG) assistant built with **custom information retrieval algorithms from scratch** — no LangChain wrapper, no black-box BM25 import.

It crawls official Python documentation (`3.11`, `3.12`, and `3.13`), indexes thousands of structured sections across a **custom field-weighted BM25 inverted index** and a **dense vector store**, merges results via **Reciprocal Rank Fusion (RRF)**, serves grounded answers with **verified citations** (via local **Ollama** or a transparently badged extractive fallback), and provides a modern **React SaaS dashboard** featuring **Trie autocomplete**, **side-by-side version diffs**, **ranking weight tuning**, and **live evaluation charts**.

---

## Main Features

- **Polite Multi-Version BFS Crawler** (`src/docsearch/crawler/`) — Respects `robots.txt` (automatically skips EOL Python `3.10`, disallowed on `docs.python.org/robots.txt`), enforces rate limiting, exponential-backoff retries, host-locked redirects, UTF-8 decoding, content-hash deduplication, and atomic JSON resume checkpoints.
- **Custom Inverted Index & Okapi BM25 from Scratch** (`src/docsearch/indexing/`) — Code-aware tokenizer (splits `CamelCase`/`snake_case` while preserving Python keywords like `match`/`async`), pure-Python stemmer, field-weighted postings (`title=3.0`, `heading=2.0`, `body=1.0`), per-term TF/IDF score breakdowns, and safe snippet extraction.
- **Semantic Vector Search** (`src/docsearch/semantic/`) — Pluggable embedding providers (`local_lsa` word+char TF-IDF + `float32` TruncatedSVD offline, `ollama` `nomic-embed-text`, optional `sentence_transformers`) with exact-cosine NumPy store and optional **ChromaDB** backend.
- **Hybrid Search via Reciprocal Rank Fusion** (`src/docsearch/hybrid/`) — Combines BM25 + vector rankings (`score = Σ w / (k + rank)`), deduplicates by `doc_id`, supports tunable `bm25_weight` / `vector_weight` sliders from the UI, and displays per-channel contributions.
- **Grounded RAG & Security** (`src/docsearch/rag/`) — Indirect prompt-injection redaction, `<untrusted_documentation>` delimiter framing, context-window budgeting, direct Ollama HTTP client (`/api/generate`), honest extractive fallback when Ollama is offline, and strict `[S#]` citation verification.
- **Version-Aware Search & Side-by-Side Diffs** (`src/docsearch/versioning/`) — Detects version mentions & comparison intent, filters strictly before ranking, renders unified diffs with line numbers and copy button, and builds a feature availability matrix across Python releases.
- **Modern React SaaS Frontend** (`frontend/`) — Responsive sidebar shell with light/dark theme toggle, Trie autocomplete (`<0.1 ms` avg), safe JSX term highlighting (zero `dangerouslySetInnerHTML`), syntax-tinted Python code blocks, visual score breakdown charts, Analytics & Operations dashboard (live health, corpus & evaluation charts, background index rebuild polling), dedicated Search History view, form validation, and toast notifications.
- **Production Backend & DevOps** — Modular FastAPI + Pydantic v2 API, TTL LRU query cache, sliding-window rate limiter, security headers, SQLite WAL (PostgreSQL DSN ready), auto-indexing Docker entrypoint, Docker Compose, Render/Railway configs, GitHub Actions CI, and 21 automated tests.

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Backend & API** | Python 3.12, FastAPI, Pydantic v2, Uvicorn, HTTPX |
| **Crawler & Parsing** | Requests, BeautifulSoup4, `lxml`, `urllib.robotparser` |
| **Search & IR** | Custom Inverted Index, Okapi BM25, Porter-style Stemmer, RRF, Frequency-Weighted Trie |
| **Semantic & RAG** | NumPy, scikit-learn (Word+Char TF-IDF + TruncatedSVD), optional ChromaDB / SentenceTransformers, Ollama REST API |
| **Frontend** | React 18, Vite 5, Modern CSS Design System (Light/Dark) |
| **Database** | SQLite (WAL mode default), PostgreSQL DSN supported via `psycopg` |
| **Testing & DevOps** | Pytest, Docker, Docker Compose, Nginx, GitHub Actions, Render & Railway configs |

---

## Architecture Overview

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full diagram, database schema, Big-O complexity table, and security controls.

```text
Offline:  docs.python.org (3.11, 3.12, 3.13) -> DocCrawler -> data/processed/*.jsonl
          -> build_index.py -> BM25 InvertedIndex + LSA VectorStore + AutocompleteTrie

Online:   React UI (Vite / Nginx) -> FastAPI (/api/*) -> Rate Limiter & TTL LRU Cache
          -> Hybrid RRF (BM25 + Vectors) -> RAG (Sanitizer -> Ollama/Extractive -> Citation Verifier)
          -> Version Diff & Availability | SQLite/PostgreSQL History & Reindex Jobs
```

## Screenshots

Run the app locally or inspect these four primary views in the UI:
1. **Search & RAG Workspace** — Hero landing, Trie autocomplete dropdown, tuning sliders, grounded answer with inline `[S#]` citations, and visual ranking signal breakdown.
2. **Version Diff & Availability** — Side-by-side comparison panes, availability matrix across Python 3.11/3.12/3.13, and unified diff with line numbers.
3. **Analytics & Operations Dashboard** — KPI cards, BM25 vs Vector vs Hybrid grouped bar chart, corpus distribution, p95 latency bars, verified evaluation table, RAG citation stats, and one-click background index rebuild.
4. **Search History** — Persistent filterable query table with click-to-rerun and clear-all action.

*(Light and dark modes are supported across all views.)*

---

## Measured Evaluation & Benchmark Results

Verified locally on **2,893 crawled official Python documentation sections** (`3.11`: 876, `3.12`: 967, `3.13`: 1,050; `12,018` stemmed terms; `256`-dim `float32` vectors; `2,142` Trie terms; `40.75s` index build time):

### Retrieval Quality (`eval/queries.json` — 55 curated queries, K=5)

| Retriever | Precision@5 | Recall@5 | MRR | NDCG@5 | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| **BM25 (Custom)** | `0.2400` | `0.9818` | `0.9152` | `0.8847` | `6.27` | `10.86` |
| **Vector (`local_lsa`)** | `0.2364` | `0.9727` | `0.9273` | `0.8576` | `25.78` | `30.45` |
| **Hybrid (RRF)** | `0.2400` | `0.9818` | **`0.9333`** | `0.8689` | `47.69` | `55.81` |

*Note:* Most queries target 1–2 canonical pages, so page-deduplicated Precision@5 caps near `0.20–0.24` while achieving **98.18% Recall@5** and **0.9333 MRR**.

- **RAG Grounded Eval (12 cases, extractive mode):** `pass_rate = 1.0000`, `citation_integrity = 1.0000`
- **Cold Latency (`scripts/benchmark.py`):** BM25 `p50 6.18 ms`, Vector `p50 24.65 ms`, Hybrid `p50 43.50 ms`
- **Concurrent Hybrid (8 workers, 64 reqs):** `45.33 req/s` (`p50 0.01 ms` cached, `p95 702.93 ms`)
- **Trie Autocomplete (150 queries):** `avg 0.0734 ms`, `p95 0.2593 ms`

---

## Prerequisites

- **Python** 3.10+ (3.12 recommended)
- **Node.js** 18+ (22 recommended) & npm
- **Optional:** [Ollama](https://ollama.com) for live local LLM synthesis (`llama3.2`)
- **Optional:** Docker & Docker Compose

## Installation & Environment Setup

### 1. Backend (Windows PowerShell)

```powershell
cd docsearch
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env

# Build search indexes from the included crawled dataset (~40s, works offline!)
python scripts/build_index.py

# Start FastAPI backend
$env:PYTHONPATH = "src"
uvicorn docsearch.api.main:app --reload --port 8000
```

### 1. Backend (Linux / macOS)

```bash
cd docsearch
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python3 scripts/build_index.py
PYTHONPATH=src uvicorn docsearch.api.main:app --reload --port 8000
```

API interactive docs: `http://localhost:8000/docs`

### 2. Frontend

```powershell
cd docsearch\frontend
Copy-Item .env.example .env   # leave VITE_API_BASE empty for local Vite proxy
npm install
npm run dev
```

Open: `http://localhost:5173`

### 3. Optional: Enable Local Ollama LLM

```powershell
ollama pull llama3.2
ollama serve
```

DocSearch detects Ollama automatically at `OLLAMA_BASE_URL` (`http://localhost:11434`).

### Key Environment Variables

| Variable | File | Default | Description |
|---|---|---|---|
| `APP_ENV` | `.env` | `development` | Set `production` for JSON structured logs |
| `DATA_DIR` | `.env` | `data` | Directory holding `processed/`, `index/`, and SQLite DB |
| `DATABASE_URL` | `.env` | `sqlite:///data/docsearch.db` | Switch to `postgresql://...` (with `psycopg`) for prod |
| `CORS_ORIGINS` | `.env` | `http://localhost:5173,...` | Comma-separated allowed frontend origins |
| `API_RATE_LIMIT_PER_MINUTE` | `.env` | `60` | Sliding-window rate limit per IP |
| `EMBEDDING_PROVIDER` | `.env` | `local_lsa` | `local_lsa`, `ollama`, or `sentence_transformers` |
| `VECTOR_STORE_BACKEND` | `.env` | `numpy` | `numpy` or `chromadb` |
| `OLLAMA_BASE_URL` | `.env` | `http://localhost:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `.env` | `llama3.2` | Local LLM model tag |
| `VITE_API_BASE` | `frontend/.env` | *(empty)* | Set to deployed backend URL (no trailing slash) |

---

## API Documentation

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Health check, index count, embedding/vector backend, Ollama status, cache stats |
| `GET` | `/api/meta` | Indexed versions, categories, vocab & Trie size |
| `POST` | `/api/search` | Search (`hybrid` / `bm25` / `vector`) with filters, weights, and score breakdown |
| `GET` | `/api/autocomplete?q=&limit=` | Trie prefix suggestions |
| `POST` | `/api/rag` | Grounded answer with verified `[S#]` citations |
| `POST` | `/api/compare` | Side-by-side section diff between two Python versions |
| `POST` | `/api/availability` | Feature availability check across all indexed versions |
| `GET` / `DELETE` | `/api/history` | List or clear persistent search history |
| `GET` | `/api/metrics` | Live index/cache stats, retrieval eval, RAG eval, and benchmark reports |
| `POST` | `/api/reindex` | Trigger asynchronous background index rebuild |
| `GET` | `/api/jobs/{job_id}` | Poll background reindex job status |

---

## Testing & CLI Commands

```powershell
# Automated tests (21 unit, integration, security & API tests)
pytest -v

# Production frontend build
cd frontend && npm run build

# Re-crawl official Python docs (respects robots.txt)
python scripts/crawl.py --versions 3.11,3.12,3.13 --max-pages 55

# Rebuild BM25 + vector + Trie indexes
python scripts/build_index.py

# Run 55-query retrieval evaluation + 12-case RAG citation evaluation
python scripts/evaluate.py --k 5

# Run cold latency, concurrency & Trie benchmarks
python scripts/benchmark.py
```

---

## Docker Instructions

```bash
docker compose up --build
```

- `Dockerfile.backend` runs `scripts/docker-entrypoint.sh`, which **automatically builds the search index from `data/processed/` on first boot** if `data/index/` is absent, and honors dynamic `PORT` environment variables.
- Frontend: `http://localhost:3000` (Nginx proxies `/api/*` to the backend container)
- Backend health: `http://localhost:8000/api/health`

---

## Deployment Guide

*Note: This application has been prepared and verified locally; live cloud deployment has not been executed.*

### Recommended Free / Low-Cost Hosting

| Service | Best For | Config Included |
|---|---|---|
| **Render** | Easiest full-stack (Docker API + Static React site) | `render.yaml` |
| **Railway** | Fast Docker backend with persistent volume & PostgreSQL | `railway.json` |
| **Vercel / Netlify** | Ultra-fast global CDN hosting for `frontend/` | Set Root Dir = `frontend`, Build = `npm run build`, Output = `dist`, `VITE_API_BASE` = backend URL |
| **Fly.io** | Containerized FastAPI near users with persistent volumes | Uses `Dockerfile.backend` |

### Deployment Steps (Render Blueprint)

1. Push the unzipped project (excluding `.env` and `node_modules`) to GitHub.
2. On Render, click **New → Blueprint** and connect your repository (uses `render.yaml`).
3. Set `CORS_ORIGINS` on `docsearch-api` to your deployed frontend URL (e.g. `https://docsearch-web.onrender.com`).
4. Set `VITE_API_BASE` on `docsearch-web` to your deployed backend URL (e.g. `https://docsearch-api.onrender.com`).
5. First backend boot auto-builds the index (~40s) and passes `/api/health`.
6. *(Optional)* Attach a managed PostgreSQL database and set `DATABASE_URL` (install `psycopg[binary]`).

---

## Archive Information

See [ZIP_CONTENTS.md](ZIP_CONTENTS.md) for the exact breakdown of why `project-optimized.zip` is **under 18 MB** while retaining all source code, tests, docs, configs, and the full 2,893-section crawled dataset.

## Additional Documentation

- [System Architecture, Schema & Complexity](docs/ARCHITECTURE.md)
- [50 Interview Questions & 5-Minute Pitch](docs/INTERVIEW_GUIDE.md)
- [Verified Resume Bullet Points](docs/RESUME_BULLETS.md)
- [ZIP Contents Breakdown](ZIP_CONTENTS.md)

## Known Limitations & Future Improvements

- **Embeddings:** Offline `local_lsa` captures lexical/subword/co-occurrence similarity rather than deep neural semantics; switch `EMBEDDING_PROVIDER=ollama` (`nomic-embed-text`) or `sentence_transformers` when hosting with more RAM/GPU.
- **LLM Hosting:** Cloud free tiers do not run Ollama GPUs; answers transparently use grounded extractive mode unless `OLLAMA_BASE_URL` points to a reachable Ollama instance.
- **Persistence on Ephemeral Containers:** SQLite history resets on container redeploy unless backed by a persistent volume or PostgreSQL `DATABASE_URL`.
- **Future Work:** Cross-encoder reranking, multi-language doc ingestion (MDN/Rust/Go), incremental sitemap-based recrawling, user authentication, and Redis-backed distributed caching/rate limiting.
