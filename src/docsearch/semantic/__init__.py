"""Semantic embeddings and persistent vector search (Stage 4)."""

from __future__ import annotations

from docsearch.semantic.embeddings import BaseEmbedder, LocalLSAEmbedder, OllamaEmbedder, build_embedder
from docsearch.semantic.vector_store import (
    BaseVectorStore,
    ChromaVectorStore,
    NumpyVectorStore,
    VectorResult,
    build_vector_store,
)

__all__ = [
    "BaseEmbedder",
    "BaseVectorStore",
    "ChromaVectorStore",
    "LocalLSAEmbedder",
    "NumpyVectorStore",
    "OllamaEmbedder",
    "VectorResult",
    "build_embedder",
    "build_vector_store",
]
