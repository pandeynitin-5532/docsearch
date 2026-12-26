"""Retrieval-Augmented Generation (RAG) pipeline with grounding & prompt-injection defense (Stage 6)."""

from docsearch.rag.citations import Citation, verify_citations
from docsearch.rag.pipeline import RAGAnswer, RAGPipeline

__all__ = ["Citation", "RAGAnswer", "RAGPipeline", "verify_citations"]
