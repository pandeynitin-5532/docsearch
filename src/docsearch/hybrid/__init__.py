"""Hybrid search combining BM25 and vector retrieval via Reciprocal Rank Fusion (Stage 5)."""

from docsearch.hybrid.rrf import HybridResult, HybridRetriever, reciprocal_rank_fusion

__all__ = ["HybridResult", "HybridRetriever", "reciprocal_rank_fusion"]
