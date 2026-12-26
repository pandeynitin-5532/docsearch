"""Pydantic v2 request and response validation schemas for DocSearch API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

SearchMode = Literal["bm25", "vector", "hybrid"]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=400, description="Search query string")
    mode: SearchMode = Field(default="hybrid", description="Retrieval strategy")
    version: str = Field(default="all", max_length=20, description="Python version filter or 'all'")
    category: str = Field(default="all", max_length=40, description="Docs category filter or 'all'")
    top_k: int = Field(default=10, ge=1, le=50)
    bm25_weight: float = Field(default=1.0, ge=0.0, le=5.0)
    vector_weight: float = Field(default=1.0, ge=0.0, le=5.0)


class RAGRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=400)
    version: str = Field(default="all", max_length=20)
    category: str = Field(default="all", max_length=40)
    top_k: int = Field(default=6, ge=1, le=12)
    use_llm: bool = Field(default=True, description="Use Ollama LLM when available; otherwise extractive fallback")


class CompareRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=300)
    version_a: str = Field(..., min_length=1, max_length=20)
    version_b: str = Field(..., min_length=1, max_length=20)
    doc_path: str | None = Field(default=None, max_length=200)


class AvailabilityRequest(BaseModel):
    feature: str = Field(..., min_length=1, max_length=200)


class ReindexResponse(BaseModel):
    job_id: str
    status: str
    message: str


class HealthResponse(BaseModel):
    status: str
    version: str
    indexed_docs: int
    vocab_size: int
    versions: list[str]
    embedding_provider: str
    vector_backend: str
    ollama_available: bool
    cache: dict[str, Any]
