"""Search evaluation framework (Stage 3)."""

from docsearch.evaluation.metrics import (
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)

__all__ = ["ndcg_at_k", "precision_at_k", "recall_at_k", "reciprocal_rank"]
