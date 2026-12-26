"""FastAPI application entry point with validation, rate limiting, security headers & structured errors."""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from docsearch import __version__
from docsearch.api.rate_limit import SlidingWindowRateLimiter
from docsearch.api.schemas import (
    AvailabilityRequest,
    CompareRequest,
    HealthResponse,
    RAGRequest,
    ReindexResponse,
    SearchRequest,
)
from docsearch.api.service import SearchEngineService
from docsearch.config import get_settings
from docsearch.logging_utils import configure_logging

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level, json_format=(settings.app_env == "production"))
    rate_limiter = SlidingWindowRateLimiter(max_per_minute=settings.api_rate_limit_per_minute)
    service = SearchEngineService(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        logger.info("DocSearch API starting (docs=%d, versions=%s)", service.index.total_docs, sorted(service.index.versions))
        yield
        logger.info("DocSearch API shutting down")

    app = FastAPI(
        title="DocSearch API",
        description="Version-aware hybrid search (BM25 + Vectors + RRF) and grounded RAG engine for Python docs.",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.service = service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )

    @app.middleware("http")
    async def security_and_rate_limit(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:12]
        client_ip = request.client.host if request.client else "unknown"

        # Rate-limit mutating/search API routes (skip health check)
        if request.url.path.startswith("/api/") and request.url.path != "/api/health":
            allowed, remaining = rate_limiter.allow(client_ip)
            if not allowed:
                return JSONResponse(
                    status_code=429,
                    content={"error": "Rate limit exceeded. Please wait before retrying.", "request_id": req_id},
                    headers={"X-Request-ID": req_id, "X-RateLimit-Remaining": "0"},
                )
        else:
            remaining = settings.api_rate_limit_per_minute

        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        return response

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "detail": type(exc).__name__},
        )

    @app.get("/api/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            indexed_docs=service.index.total_docs,
            vocab_size=service.index.vocab_size,
            versions=sorted(service.index.versions),
            embedding_provider=service.embedder.provider_name,
            vector_backend=settings.vector_store_backend,
            ollama_available=service.ollama.is_available(timeout=0.5),
            cache=service.cache.stats(),
        )

    @app.get("/api/meta", tags=["system"])
    def meta():
        return {
            "versions": sorted(service.index.versions),
            "categories": sorted(service.index.categories),
            "total_docs": service.index.total_docs,
            "vocab_size": service.index.vocab_size,
            "trie_terms": service.trie.size,
            "ollama_model": settings.ollama_model,
            "ollama_available": service.ollama.is_available(timeout=0.5),
        }

    @app.post("/api/search", tags=["search"])
    def search(req: SearchRequest):
        return service.search(
            query=req.query,
            mode=req.mode,
            version=req.version,
            category=req.category,
            top_k=req.top_k,
            bm25_weight=req.bm25_weight,
            vector_weight=req.vector_weight,
        )

    @app.get("/api/autocomplete", tags=["search"])
    def autocomplete(
        q: str = Query(..., min_length=1, max_length=80),
        limit: int = Query(8, ge=1, le=20),
    ):
        return service.suggest(q, limit=limit)

    @app.post("/api/rag", tags=["rag"])
    def rag_answer(req: RAGRequest):
        return service.ask(
            question=req.question,
            version=req.version,
            category=req.category,
            top_k=req.top_k,
            use_llm=req.use_llm,
        )

    @app.post("/api/compare", tags=["versioning"])
    def compare(req: CompareRequest):
        if req.version_a == req.version_b:
            raise HTTPException(status_code=400, detail="version_a and version_b must be different.")
        return service.compare(
            query=req.query,
            version_a=req.version_a,
            version_b=req.version_b,
            doc_path=req.doc_path,
        )

    @app.post("/api/availability", tags=["versioning"])
    def availability(req: AvailabilityRequest):
        return service.availability(req.feature)

    @app.get("/api/history", tags=["history"])
    def get_history(limit: int = Query(25, ge=1, le=100)):
        return {"items": service.db.get_history(limit=limit)}

    @app.delete("/api/history", tags=["history"])
    def clear_history():
        deleted = service.db.clear_history()
        return {"deleted": deleted}

    @app.get("/api/metrics", tags=["evaluation"])
    def metrics():
        return service.get_metrics()

    @app.post("/api/reindex", response_model=ReindexResponse, tags=["admin"])
    def reindex():
        job_id = service.trigger_reindex_async()
        return ReindexResponse(
            job_id=job_id,
            status="queued",
            message="Background reindex job started.",
        )

    @app.get("/api/jobs/{job_id}", tags=["admin"])
    def job_status(job_id: str):
        job = service.db.get_index_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    return app


app = create_app()
