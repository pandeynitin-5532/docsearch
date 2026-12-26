# ZIP Contents — `project-optimized.zip`

This document explains what is included in and excluded from `project-optimized.zip`, created to keep the downloadable archive well under the **20 MB limit** (target **≤ 18 MB**) without removing any source code, documentation, tests, or crawled dataset.

## Why the Original ZIP Was 37.24 MB

| Artifact | Raw Size | Compressed in Original ZIP | Reason for Exclusion |
|---|---:|---:|---|
| `data/index/lsa_model.pkl` | 32.42 MB | **27.76 MB** | Deterministic SVD model rebuilt from `data/processed/` in ~32s |
| `data/index/bm25_index.json` | 12.37 MB | **2.74 MB** | Deterministic inverted index rebuilt in ~9s |
| `data/index/vector_store.npz` | 2.63 MB | **2.63 MB** | Deterministic dense vectors rebuilt from `lsa_model.pkl` |
| `data/index/vector_meta.json` | 7.80 MB | **1.94 MB** | Duplicate text metadata already present in `data/processed/*.jsonl` |
| `data/index/trie.json` | 0.04 MB | 0.01 MB | Deterministic Trie rebuilt in ~0.1s |
| `data/index/build_stats.json` | <0.01 MB | <0.01 MB | Generated during index build |

Together, the regenerable `data/index/` folder accounted for **~35.1 MB (~94%)** of the original archive.

## Included in `project-optimized.zip`

- **Backend & Core Search Engine (`src/docsearch/`)**: Crawler, custom tokenizer/stemmer/inverted index/BM25, semantic embeddings & vector stores, hybrid RRF fusion, RAG pipeline with prompt-injection defense & citation verifier, version comparison & diffing, Trie autocomplete, SQLite/PostgreSQL storage, and FastAPI app.
- **React Frontend (`frontend/`)**: Complete source code, `package.json`, `package-lock.json`, `vite.config.js`, `nginx.conf`, `index.html`, and `frontend/.env.example`.
- **Crawled Official Python Docs Dataset (`data/processed/` + `data/crawl_state/`)**: All **2,893 structured sections** across Python `3.11`, `3.12`, and `3.13` (~1.94 MB compressed!) so you can rebuild the full index offline with zero re-crawling.
- **CLI Scripts (`scripts/`)**: `crawl.py`, `build_index.py`, `evaluate.py`, `benchmark.py`, and `docker-entrypoint.sh`.
- **Evaluation Suite & Reports (`eval/`)**: 55 curated search queries (`queries.json`), 12 RAG Q&A cases (`rag_eval.json`), and verified JSON/Markdown reports (`eval/reports/`).
- **Automated Tests (`tests/`)**: All 21 pytest unit/integration/security tests.
- **Deployment & DevOps**: `Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml`, `render.yaml`, `railway.json`, `.github/workflows/ci.yml`, `Makefile`, `pyproject.toml`, `requirements.txt`, `.env.example`, `.gitignore`.
- **Documentation**: `README.md`, `ZIP_CONTENTS.md`, `docs/ARCHITECTURE.md`, `docs/INTERVIEW_GUIDE.md`, and `docs/RESUME_BULLETS.md`.

## Safely Excluded (Regenerable / Runtime / Sensitive)

| Path / Pattern | Reason Excluded | How to Regenerate |
|---|---|---|
| `data/index/` | Large binary/JSON search & SVD indexes (~35 MB compressed) | `python scripts/build_index.py` (~40s offline from `data/processed/`) — *also auto-built by Docker entrypoint on first boot!* |
| `frontend/node_modules/` | Installed npm packages (~41 MB) | `cd frontend && npm install` |
| `frontend/dist/` | Reproducible Vite production bundle | `cd frontend && npm run build` (~1s) |
| `data/raw/` | Optional raw HTML cache | Re-created only if crawling with raw cache |
| `data/docsearch.db*` | Local runtime SQLite search history DB | Auto-created on FastAPI startup |
| `.venv/`, `venv/` | Local Python virtual environment | `python -m venv .venv && pip install -r requirements.txt` |
| `__pycache__/`, `*.pyc`, `.pytest_cache/` | Python bytecode & pytest caches | Regenerated automatically |
| `.git/` | Git metadata (when present) | `git init` |
| `.env` | Never package real secrets/credentials | Copy `.env.example` to `.env` |
| Logs, `*.tmp`, `.DS_Store`, `Thumbs.db` | Temporary/OS files | Not needed |

## Quick Rebuild After Unzipping

```powershell
# 1. Build search indexes from the included crawled docs (~40s, no internet needed)
python scripts/build_index.py

# 2. Or let Docker do it automatically on first startup
docker compose up --build
```
