"""Information retrieval quality metrics: Precision@K, Recall@K, MRR, NDCG@K."""

from __future__ import annotations

import math
from typing import Sequence


def precision_at_k(relevances: Sequence[int], k: int) -> float:
    """Fraction of top-K retrieved items that are relevant (rel > 0)."""
    if k <= 0:
        return 0.0
    top = relevances[:k]
    if not top:
        return 0.0
    hits = sum(1 for r in top if r > 0)
    return hits / float(k)


def recall_at_k(relevances: Sequence[int], total_relevant: int, k: int) -> float:
    """Fraction of all known relevant targets captured in top-K."""
    if k <= 0 or total_relevant <= 0:
        return 0.0
    hits = sum(1 for r in relevances[:k] if r > 0)
    return min(1.0, hits / float(total_relevant))


def reciprocal_rank(relevances: Sequence[int]) -> float:
    """1 / rank of the first relevant result (1-indexed), or 0.0 if none found."""
    for idx, rel in enumerate(relevances, start=1):
        if rel > 0:
            return 1.0 / float(idx)
    return 0.0


def dcg_at_k(relevances: Sequence[int], k: int) -> float:
    """Discounted Cumulative Gain at K."""
    if k <= 0:
        return 0.0
    score = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            score += (2**rel - 1) / math.log2(idx + 1)
    return score


def ndcg_at_k(relevances: Sequence[int], ideal_relevances: Sequence[int], k: int) -> float:
    """Normalized Discounted Cumulative Gain at K (0.0 to 1.0)."""
    if k <= 0:
        return 0.0
    ideal = sorted(ideal_relevances, reverse=True)
    idcg = dcg_at_k(ideal, k)
    if idcg <= 0.0:
        return 0.0
    return min(1.0, dcg_at_k(relevances, k) / idcg)
