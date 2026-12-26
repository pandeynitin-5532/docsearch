"""BM25 ranking algorithm implemented from scratch with title/heading field boosting."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from docsearch.indexing.inverted_index import InvertedIndex
from docsearch.indexing.snippets import build_snippet, find_highlight_terms
from docsearch.indexing.text_processing import tokenize


@dataclass
class BM25Result:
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


class BM25Retriever:
    """Field-weighted Okapi BM25 retriever implemented from scratch (no external BM25 library).

    Formula per query term t and document d:
        IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
        tf_weighted = w_title * tf_title + w_heading * tf_heading + tf_body
        dl_weighted = w_title * len_title + w_heading * len_heading + len_body
        BM25(t, d) = IDF(t) * (tf_weighted * (k1 + 1)) / (tf_weighted + k1 * (1 - b + b * dl_weighted / avgdl_weighted))
    """

    def __init__(
        self,
        index: InvertedIndex,
        k1: float = 1.5,
        b: float = 0.75,
        title_boost: float = 3.0,
        heading_boost: float = 2.0,
    ) -> None:
        self.index = index
        self.k1 = k1
        self.b = b
        self.title_boost = title_boost
        self.heading_boost = heading_boost

    def _idf(self, term: str) -> float:
        n = self.index.total_docs
        df = self.index.doc_freq.get(term, 0)
        if n == 0 or df == 0:
            return 0.0
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def _avg_weighted_len(self) -> float:
        return max(
            1.0,
            self.title_boost * self.index.avg_title_len
            + self.heading_boost * self.index.avg_heading_len
            + self.index.avg_body_len,
        )

    def search(
        self,
        query: str,
        top_k: int = 10,
        version: str | None = None,
        category: str | None = None,
        doc_path: str | None = None,
    ) -> list[BM25Result]:
        """Rank matching sections using BM25 with optional version/category filters."""
        query_terms = tokenize(query)
        if not query_terms or self.index.total_docs == 0:
            return []

        unique_terms = list(dict.fromkeys(query_terms))
        avg_dl = self._avg_weighted_len()
        scores: dict[int, float] = {}
        term_contribs: dict[int, dict[str, dict[str, float]]] = {}

        for term in unique_terms:
            postings = self.index.get_postings(term)
            if not postings:
                continue
            idf = self._idf(term)
            for doc_idx, t_tf, h_tf, b_tf in postings:
                doc = self.index.get_document(doc_idx)
                if version and version != "all" and doc.get("version") != version:
                    continue
                if category and category != "all" and doc.get("category") != category:
                    continue
                if doc_path and doc.get("doc_path") != doc_path:
                    continue

                tf_weighted = self.title_boost * t_tf + self.heading_boost * h_tf + b_tf
                if tf_weighted <= 0:
                    continue

                dl_weighted = (
                    self.title_boost * self.index.title_lengths[doc_idx]
                    + self.heading_boost * self.index.heading_lengths[doc_idx]
                    + self.index.body_lengths[doc_idx]
                )
                denom = tf_weighted + self.k1 * (1.0 - self.b + self.b * (dl_weighted / avg_dl))
                contrib = idf * (tf_weighted * (self.k1 + 1.0)) / denom

                scores[doc_idx] = scores.get(doc_idx, 0.0) + contrib
                term_contribs.setdefault(doc_idx, {})[term] = {
                    "score": round(contrib, 4),
                    "idf": round(idf, 4),
                    "title_tf": t_tf,
                    "heading_tf": h_tf,
                    "body_tf": b_tf,
                }

        ranked = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:top_k]
        highlight_terms = find_highlight_terms(query)
        results: list[BM25Result] = []
        for doc_idx, score in ranked:
            doc = self.index.get_document(doc_idx)
            matched = term_contribs.get(doc_idx, {})
            # Small bonus indicator in explanation for multi-term coverage
            coverage = len(matched) / max(1, len(unique_terms))
            results.append(
                BM25Result(
                    doc_id=str(doc["doc_id"]),
                    score=round(score, 6),
                    version=str(doc.get("version", "")),
                    url=str(doc.get("url", "")),
                    page_url=str(doc.get("page_url", "")),
                    doc_path=str(doc.get("doc_path", "")),
                    page_title=str(doc.get("page_title", "")),
                    heading=str(doc.get("heading", "")),
                    heading_path=list(doc.get("heading_path", [])),
                    category=str(doc.get("category", "general")),
                    snippet=build_snippet(str(doc.get("text", "")), query),
                    highlight_terms=highlight_terms,
                    text=str(doc.get("text", "")),
                    code_blocks=list(doc.get("code_blocks", [])),
                    explanation={
                        "method": "bm25",
                        "bm25_score": round(score, 4),
                        "query_coverage": round(coverage, 2),
                        "matched_terms": matched,
                        "params": {
                            "k1": self.k1,
                            "b": self.b,
                            "title_boost": self.title_boost,
                            "heading_boost": self.heading_boost,
                        },
                    },
                )
            )
        return results
