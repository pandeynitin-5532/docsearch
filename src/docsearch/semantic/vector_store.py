"""Persistent vector stores: exact NumPy cosine store and optional ChromaDB backend."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from docsearch.indexing.snippets import build_snippet, find_highlight_terms

logger = logging.getLogger(__name__)


@dataclass
class VectorResult:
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


class BaseVectorStore(ABC):
    @abstractmethod
    def build(self, documents: list[dict[str, Any]], vectors: np.ndarray) -> None:
        """Store documents and matching L2-normalized vectors."""

    @abstractmethod
    def search(
        self,
        query_vector: np.ndarray,
        query_text: str,
        top_k: int = 10,
        version: str | None = None,
        category: str | None = None,
        doc_path: str | None = None,
    ) -> list[VectorResult]:
        """Return top-K semantically similar documents by cosine similarity."""

    @abstractmethod
    def save(self, index_dir: Path) -> None:
        """Persist store to disk."""

    @abstractmethod
    def load(self, index_dir: Path) -> None:
        """Load persisted store from disk."""

    @property
    @abstractmethod
    def count(self) -> int:
        """Total indexed vectors."""


class NumpyVectorStore(BaseVectorStore):
    """Exact cosine-similarity vector store backed by a compressed .npz matrix and JSON metadata."""

    backend_name = "numpy"

    def __init__(self) -> None:
        self.vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.documents: list[dict[str, Any]] = []
        self._versions: np.ndarray = np.array([], dtype=object)
        self._categories: np.ndarray = np.array([], dtype=object)
        self._doc_paths: np.ndarray = np.array([], dtype=object)

    @property
    def count(self) -> int:
        return len(self.documents)

    def _rebuild_filter_arrays(self) -> None:
        self._versions = np.array([str(d.get("version", "")) for d in self.documents], dtype=object)
        self._categories = np.array([str(d.get("category", "general")) for d in self.documents], dtype=object)
        self._doc_paths = np.array([str(d.get("doc_path", "")) for d in self.documents], dtype=object)

    def build(self, documents: list[dict[str, Any]], vectors: np.ndarray) -> None:
        if len(documents) != len(vectors):
            raise ValueError("Document count must match vector row count")
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.vectors = arr / norms
        self.documents = list(documents)
        self._rebuild_filter_arrays()

    def search(
        self,
        query_vector: np.ndarray,
        query_text: str,
        top_k: int = 10,
        version: str | None = None,
        category: str | None = None,
        doc_path: str | None = None,
    ) -> list[VectorResult]:
        if self.count == 0 or self.vectors.size == 0:
            return []

        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            return []
        q = q / q_norm

        # Cosine similarity = dot product for L2-normalized vectors
        sims = self.vectors @ q

        # Apply metadata filters using boolean mask
        mask = np.ones(self.count, dtype=bool)
        if version and version != "all":
            mask &= self._versions == version
        if category and category != "all":
            mask &= self._categories == category
        if doc_path:
            mask &= self._doc_paths == doc_path

        candidate_indices = np.flatnonzero(mask)
        if candidate_indices.size == 0:
            return []

        cand_scores = sims[candidate_indices]
        k = min(top_k, candidate_indices.size)
        if k < candidate_indices.size:
            top_local = np.argpartition(cand_scores, -k)[-k:]
            top_local = top_local[np.argsort(cand_scores[top_local])[::-1]]
        else:
            top_local = np.argsort(cand_scores)[::-1]

        highlight_terms = find_highlight_terms(query_text)
        results: list[VectorResult] = []
        for pos in top_local:
            idx = int(candidate_indices[pos])
            score = float(sims[idx])
            doc = self.documents[idx]
            results.append(
                VectorResult(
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
                    snippet=build_snippet(str(doc.get("text", "")), query_text),
                    highlight_terms=highlight_terms,
                    text=str(doc.get("text", "")),
                    code_blocks=list(doc.get("code_blocks", [])),
                    explanation={
                        "method": "vector",
                        "cosine_similarity": round(score, 4),
                        "backend": self.backend_name,
                        "dimensions": int(self.vectors.shape[1]),
                    },
                )
            )
        return results

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        vec_tmp = index_dir / "vector_store.tmp.npz"
        vec_target = index_dir / "vector_store.npz"
        np.savez_compressed(vec_tmp, vectors=self.vectors)
        vec_tmp.replace(vec_target)

        meta_tmp = index_dir / "vector_meta.tmp"
        meta_target = index_dir / "vector_meta.json"
        meta_tmp.write_text(json.dumps(self.documents, ensure_ascii=False), encoding="utf-8")
        meta_tmp.replace(meta_target)

    def load(self, index_dir: Path) -> None:
        vec_target = index_dir / "vector_store.npz"
        meta_target = index_dir / "vector_meta.json"
        with np.load(vec_target) as data:
            self.vectors = np.asarray(data["vectors"], dtype=np.float32)
        self.documents = json.loads(meta_target.read_text(encoding="utf-8"))
        self._rebuild_filter_arrays()


class ChromaVectorStore(BaseVectorStore):
    """Optional persistent ChromaDB vector store backend."""

    backend_name = "chromadb"

    def __init__(self, persist_dir: Path, collection_name: str = "docsearch_python_docs") -> None:
        try:
            import chromadb  # type: ignore
        except ImportError as exc:
            raise ImportError("chromadb is not installed. Run: pip install chromadb") from exc
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name, metadata={"hnsw:space": "cosine"}
        )

    @property
    def count(self) -> int:
        return int(self._collection.count())

    def build(self, documents: list[dict[str, Any]], vectors: np.ndarray) -> None:
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )
        batch = 256
        for start in range(0, len(documents), batch):
            docs_slice = documents[start : start + batch]
            vecs_slice = vectors[start : start + batch]
            self._collection.add(
                ids=[str(d["doc_id"]) for d in docs_slice],
                embeddings=vecs_slice.tolist(),
                documents=[str(d.get("text", "")) for d in docs_slice],
                metadatas=[
                    {
                        "version": str(d.get("version", "")),
                        "url": str(d.get("url", "")),
                        "page_url": str(d.get("page_url", "")),
                        "doc_path": str(d.get("doc_path", "")),
                        "page_title": str(d.get("page_title", "")),
                        "heading": str(d.get("heading", "")),
                        "category": str(d.get("category", "general")),
                        "heading_path": json.dumps(d.get("heading_path", [])),
                        "code_blocks": json.dumps(d.get("code_blocks", [])),
                    }
                    for d in docs_slice
                ],
            )

    def search(
        self,
        query_vector: np.ndarray,
        query_text: str,
        top_k: int = 10,
        version: str | None = None,
        category: str | None = None,
        doc_path: str | None = None,
    ) -> list[VectorResult]:
        clauses: list[dict[str, Any]] = []
        if version and version != "all":
            clauses.append({"version": version})
        if category and category != "all":
            clauses.append({"category": category})
        if doc_path:
            clauses.append({"doc_path": doc_path})
        where = clauses[0] if len(clauses) == 1 else ({"$and": clauses} if len(clauses) > 1 else None)

        res = self._collection.query(
            query_embeddings=[np.asarray(query_vector, dtype=np.float32).tolist()],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        ids = (res.get("ids") or [[]])[0]
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        highlight_terms = find_highlight_terms(query_text)

        out: list[VectorResult] = []
        for doc_id, text, meta, dist in zip(ids, docs, metas, dists):
            sim = max(0.0, 1.0 - float(dist))
            out.append(
                VectorResult(
                    doc_id=str(doc_id),
                    score=round(sim, 6),
                    version=str(meta.get("version", "")),
                    url=str(meta.get("url", "")),
                    page_url=str(meta.get("page_url", "")),
                    doc_path=str(meta.get("doc_path", "")),
                    page_title=str(meta.get("page_title", "")),
                    heading=str(meta.get("heading", "")),
                    heading_path=json.loads(str(meta.get("heading_path", "[]"))),
                    category=str(meta.get("category", "general")),
                    snippet=build_snippet(str(text), query_text),
                    highlight_terms=highlight_terms,
                    text=str(text),
                    code_blocks=json.loads(str(meta.get("code_blocks", "[]"))),
                    explanation={"method": "vector", "cosine_similarity": round(sim, 4), "backend": "chromadb"},
                )
            )
        return out

    def save(self, index_dir: Path) -> None:
        return None  # Chroma PersistentClient saves automatically

    def load(self, index_dir: Path) -> None:
        return None


def build_vector_store(
    backend: str = "numpy",
    chroma_dir: Path | None = None,
    collection_name: str = "docsearch_python_docs",
) -> BaseVectorStore:
    if backend.strip().lower() == "chromadb" and chroma_dir is not None:
        return ChromaVectorStore(persist_dir=chroma_dir, collection_name=collection_name)
    return NumpyVectorStore()
