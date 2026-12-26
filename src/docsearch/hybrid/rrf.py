"""Reciprocal Rank Fusion (RRF) combining BM25 keyword and dense vector search."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from docsearch.indexing.bm25 import BM25Result, BM25Retriever
from docsearch.semantic.embeddings import BaseEmbedder
from docsearch.semantic.vector_store import BaseVectorStore, VectorResult


@dataclass
class HybridResult:
    doc_id: str
    score: float
    version: str
    url: str
    page_url: str
    doc_path: str
    page_title: str
    heading: str
    heading_path: list[str]
    category: str
    snippet: str
    highlight_terms: list[str]
    text: str
    code_blocks: list[str] = field(default_factory=list)
    explanation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def reciprocal_rank_fusion(
    bm25_results: list[BM25Result],
    vector_results: list[VectorResult],
    rrf_k: int = 60,
    bm25_weight: float = 1.0,
    vector_weight: float = 1.0,
    top_k: int = 10,
) -> list[HybridResult]:
    """Merge ranked lists using weighted Reciprocal Rank Fusion (RRF).

    score(d) = bm25_weight / (rrf_k + rank_bm25(d)) + vector_weight / (rrf_k + rank_vector(d))
    Deduplicates strictly by doc_id and preserves provenance and per-channel rank metadata.
    """
    fused_scores: dict[str, float] = {}
    items: dict[str, BM25Result | VectorResult] = {}
    ranks: dict[str, dict[str, Any]] = {}

    for rank, res in enumerate(bm25_results, start=1):
        contrib = bm25_weight / float(rrf_k + rank)
        fused_scores[res.doc_id] = fused_scores.get(res.doc_id, 0.0) + contrib
        items[res.doc_id] = res
        ranks.setdefault(res.doc_id, {})["bm25_rank"] = rank
        ranks[res.doc_id]["bm25_score"] = res.score
        ranks[res.doc_id]["bm25_rrf_contrib"] = round(contrib, 6)
        ranks[res.doc_id]["matched_terms"] = res.explanation.get("matched_terms", {})

    for rank, res in enumerate(vector_results, start=1):
        contrib = vector_weight / float(rrf_k + rank)
        fused_scores[res.doc_id] = fused_scores.get(res.doc_id, 0.0) + contrib
        if res.doc_id not in items:
            items[res.doc_id] = res
        ranks.setdefault(res.doc_id, {})["vector_rank"] = rank
        ranks[res.doc_id]["vector_score"] = res.score
        ranks[res.doc_id]["vector_rrf_contrib"] = round(contrib, 6)

    ordered = sorted(fused_scores.items(), key=lambda pair: (-pair[1], pair[0]))[:top_k]
    output: list[HybridResult] = []
    for doc_id, score in ordered:
        src = items[doc_id]
        info = ranks[doc_id]
        channels: list[str] = []
        if "bm25_rank" in info:
            channels.append("bm25")
        if "vector_rank" in info:
            channels.append("vector")

        output.append(
            HybridResult(
                doc_id=src.doc_id,
                score=round(score, 6),
                version=src.version,
                url=src.url,
                page_url=src.page_url,
                doc_path=src.doc_path,
                page_title=src.page_title,
                heading=src.heading,
                heading_path=list(src.heading_path),
                category=src.category,
                snippet=src.snippet,
                highlight_terms=list(src.highlight_terms),
                text=src.text,
                code_blocks=list(src.code_blocks),
                explanation={
                    "method": "hybrid_rrf",
                    "rrf_score": round(score, 6),
                    "rrf_k": rrf_k,
                    "weights": {"bm25": bm25_weight, "vector": vector_weight},
                    "channels": channels,
                    **info,
                },
            )
        )
    return output


class HybridRetriever:
    """Orchestrates parallel-style BM25 + vector retrieval and merges via RRF."""

    def __init__(
        self,
        bm25: BM25Retriever,
        embedder: BaseEmbedder,
        vector_store: BaseVectorStore,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
    ) -> None:
        self.bm25 = bm25
        self.embedder = embedder
        self.vector_store = vector_store
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight

    def search(
        self,
        query: str,
        top_k: int = 10,
        version: str | None = None,
        category: str | None = None,
        doc_path: str | None = None,
        candidate_multiplier: int = 3,
        bm25_weight: float | None = None,
        vector_weight: float | None = None,
    ) -> list[HybridResult]:
        pool = max(top_k * candidate_multiplier, 30)
        bm25_hits = self.bm25.search(
            query=query,
            top_k=pool,
            version=version,
            category=category,
            doc_path=doc_path,
        )
        q_vec = self.embedder.embed([query])[0]
        vec_hits = self.vector_store.search(
            query_vector=q_vec,
            query_text=query,
            top_k=pool,
            version=version,
            category=category,
            doc_path=doc_path,
        )
        return reciprocal_rank_fusion(
            bm25_results=bm25_hits,
            vector_results=vec_hits,
            rrf_k=self.rrf_k,
            bm25_weight=self.bm25_weight if bm25_weight is None else bm25_weight,
            vector_weight=self.vector_weight if vector_weight is None else vector_weight,
            top_k=top_k,
        )
