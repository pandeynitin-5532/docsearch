"""Custom persistent inverted index with field-level term frequencies and postings lists."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from docsearch.indexing.text_processing import tokenize


class InvertedIndex:
    """In-memory inverted index with atomic JSON persistence.

    Postings format:
        term -> list of [doc_idx, title_tf, heading_tf, body_tf]
    """

    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []
        self.doc_id_to_idx: dict[str, int] = {}
        self.postings: dict[str, list[list[int]]] = {}
        self.doc_freq: dict[str, int] = {}
        self.title_lengths: list[int] = []
        self.heading_lengths: list[int] = []
        self.body_lengths: list[int] = []
        self.avg_title_len: float = 0.0
        self.avg_heading_len: float = 0.0
        self.avg_body_len: float = 0.0
        self.versions: set[str] = set()
        self.categories: set[str] = set()

    @property
    def total_docs(self) -> int:
        return len(self.documents)

    @property
    def vocab_size(self) -> int:
        return len(self.postings)

    def add_document(self, doc: dict[str, Any]) -> int:
        """Index a single document section; skips exact duplicate doc_id."""
        doc_id = str(doc["doc_id"])
        if doc_id in self.doc_id_to_idx:
            return self.doc_id_to_idx[doc_id]

        doc_idx = len(self.documents)
        self.doc_id_to_idx[doc_id] = doc_idx
        self.documents.append(doc)

        version = str(doc.get("version", ""))
        if version:
            self.versions.add(version)
        category = str(doc.get("category", "general"))
        if category:
            self.categories.add(category)

        title_tokens = tokenize(str(doc.get("page_title", "")))
        heading_tokens = tokenize(
            f"{doc.get('heading', '')} {' '.join(doc.get('heading_path', []))}"
        )
        body_tokens = tokenize(str(doc.get("text", "")))

        self.title_lengths.append(len(title_tokens))
        self.heading_lengths.append(len(heading_tokens))
        self.body_lengths.append(len(body_tokens))

        title_tf = Counter(title_tokens)
        heading_tf = Counter(heading_tokens)
        body_tf = Counter(body_tokens)

        all_terms = set(title_tf) | set(heading_tf) | set(body_tf)
        for term in all_terms:
            entry = [doc_idx, title_tf.get(term, 0), heading_tf.get(term, 0), body_tf.get(term, 0)]
            if term not in self.postings:
                self.postings[term] = [entry]
                self.doc_freq[term] = 1
            else:
                self.postings[term].append(entry)
                self.doc_freq[term] += 1

        return doc_idx

    def finalize(self) -> None:
        """Recompute corpus average field lengths after bulk/incremental indexing."""
        n = self.total_docs
        if n == 0:
            self.avg_title_len = 0.0
            self.avg_heading_len = 0.0
            self.avg_body_len = 0.0
            return
        self.avg_title_len = sum(self.title_lengths) / n
        self.avg_heading_len = sum(self.heading_lengths) / n
        self.avg_body_len = sum(self.body_lengths) / n

    def get_document(self, doc_idx: int) -> dict[str, Any]:
        return self.documents[doc_idx]

    def get_document_by_id(self, doc_id: str) -> dict[str, Any] | None:
        idx = self.doc_id_to_idx.get(doc_id)
        return self.documents[idx] if idx is not None else None

    def get_postings(self, term: str) -> list[list[int]]:
        return self.postings.get(term, [])

    def stats(self) -> dict[str, Any]:
        by_version: dict[str, int] = {}
        for doc in self.documents:
            v = str(doc.get("version", "unknown"))
            by_version[v] = by_version.get(v, 0) + 1
        return {
            "total_docs": self.total_docs,
            "vocab_size": self.vocab_size,
            "versions": sorted(self.versions),
            "categories": sorted(self.categories),
            "docs_by_version": dict(sorted(by_version.items())),
            "avg_title_len": round(self.avg_title_len, 2),
            "avg_heading_len": round(self.avg_heading_len, 2),
            "avg_body_len": round(self.avg_body_len, 2),
        }

    def save(self, index_dir: Path) -> None:
        """Persist index metadata, postings, and document store atomically."""
        index_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "documents": self.documents,
            "postings": self.postings,
            "doc_freq": self.doc_freq,
            "title_lengths": self.title_lengths,
            "heading_lengths": self.heading_lengths,
            "body_lengths": self.body_lengths,
            "avg_title_len": self.avg_title_len,
            "avg_heading_len": self.avg_heading_len,
            "avg_body_len": self.avg_body_len,
            "versions": sorted(self.versions),
            "categories": sorted(self.categories),
        }
        target = index_dir / "bm25_index.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)

    @classmethod
    def load(cls, index_dir: Path) -> InvertedIndex:
        target = index_dir / "bm25_index.json"
        data = json.loads(target.read_text(encoding="utf-8"))
        idx = cls()
        idx.documents = data["documents"]
        idx.doc_id_to_idx = {str(doc["doc_id"]): i for i, doc in enumerate(idx.documents)}
        idx.postings = data["postings"]
        idx.doc_freq = data["doc_freq"]
        idx.title_lengths = data["title_lengths"]
        idx.heading_lengths = data["heading_lengths"]
        idx.body_lengths = data["body_lengths"]
        idx.avg_title_len = float(data["avg_title_len"])
        idx.avg_heading_len = float(data["avg_heading_len"])
        idx.avg_body_len = float(data["avg_body_len"])
        idx.versions = set(data.get("versions", []))
        idx.categories = set(data.get("categories", []))
        return idx
