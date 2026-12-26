#!/bin/sh
set -e

INDEX_FILE="${DATA_DIR:-/app/data}/index/bm25_index.json"
if [ ! -f "$INDEX_FILE" ]; then
    echo "[entrypoint] Index not found at $INDEX_FILE — building from data/processed/..."
    python3 /app/scripts/build_index.py
fi

PORT="${PORT:-8000}"
echo "[entrypoint] Starting DocSearch FastAPI server on 0.0.0.0:${PORT}"
exec uvicorn docsearch.api.main:app --host 0.0.0.0 --port "${PORT}"
