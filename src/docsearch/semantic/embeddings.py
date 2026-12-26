"""Pluggable embedding generators: Local LSA (word+char SVD), Ollama, or SentenceTransformers."""

from __future__ import annotations

import logging
import pickle
from abc import ABC, abstractmethod
from pathlib import Path

import httpx
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import Normalizer

logger = logging.getLogger(__name__)


class BaseEmbedder(ABC):
    """Common interface for converting texts into L2-normalized dense float32 vectors."""

    provider_name: str = "base"

    @abstractmethod
    def fit(self, texts: list[str]) -> None:
        """Fit internal model if needed (no-op for pretrained neural models)."""

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an (len(texts), dim) float32 array of L2-normalized vectors."""

    def save(self, path: Path) -> None:
        """Persist model artifacts to disk if applicable."""

    def load(self, path: Path) -> None:
        """Load persisted model artifacts from disk if applicable."""


class LocalLSAEmbedder(BaseEmbedder):
    """Dense semantic embedder using word + subword character n-gram TF-IDF + TruncatedSVD (LSA).

    Produces compact L2-normalized float32 vectors offline without needing a GPU or 2GB download.
    Captures morphological variants, co-occurrence topics, and partial identifier similarity.
    """

    provider_name = "local_lsa"

    def __init__(self, n_components: int = 256, random_state: int = 42) -> None:
        self.n_components = n_components
        self.random_state = random_state
        self.vectorizer: FeatureUnion | None = None
        self.svd: TruncatedSVD | None = None
        self.normalizer = Normalizer(copy=False)

    def fit(self, texts: list[str]) -> None:
        if not texts:
            raise ValueError("Cannot fit LocalLSAEmbedder on empty text list")
        self.vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        max_features=20000,
                        sublinear_tf=True,
                        token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9_.]+\b",
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        lowercase=True,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        max_features=12000,
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        sparse_matrix = self.vectorizer.fit_transform(texts)
        max_dim = max(2, min(self.n_components, sparse_matrix.shape[0] - 1, sparse_matrix.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=max_dim, random_state=self.random_state)
        self.svd.fit(sparse_matrix)
        self.svd.components_ = self.svd.components_.astype(np.float32)
        logger.info("Fitted LocalLSAEmbedder: vocab_features=%d, dim=%d", sparse_matrix.shape[1], max_dim)

    def embed(self, texts: list[str]) -> np.ndarray:
        if self.vectorizer is None or self.svd is None:
            raise RuntimeError("LocalLSAEmbedder must be fitted or loaded before calling embed()")
        if not texts:
            return np.zeros((0, self.svd.n_components), dtype=np.float32)
        sparse = self.vectorizer.transform(texts)
        dense = self.svd.transform(sparse).astype(np.float32)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return dense / norms

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump({"vectorizer": self.vectorizer, "svd": self.svd, "n_components": self.n_components}, f)
        tmp.replace(path)

    def load(self, path: Path) -> None:
        with path.open("rb") as f:
            data = pickle.load(f)
        self.vectorizer = data["vectorizer"]
        self.svd = data["svd"]
        self.n_components = data["n_components"]


class OllamaEmbedder(BaseEmbedder):
    """Neural embedding provider backed by a local Ollama server (/api/embed)."""

    provider_name = "ollama"

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "nomic-embed-text", timeout: int = 30) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def fit(self, texts: list[str]) -> None:
        return None

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            batch_size = 32
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": batch},
                )
                resp.raise_for_status()
                payload = resp.json()
                embs = payload.get("embeddings")
                if not embs:
                    raise RuntimeError(f"Ollama /api/embed returned no embeddings for model '{self.model}'")
                vectors.extend(embs)
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms


class SentenceTransformerEmbedder(BaseEmbedder):
    """Optional neural embedder using sentence-transformers when installed."""

    provider_name = "sentence_transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. Run: pip install sentence-transformers"
            ) from exc
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> None:
        return None

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        vecs = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def build_embedder(
    provider: str = "local_lsa",
    dim: int = 256,
    ollama_base_url: str = "http://localhost:11434",
    ollama_embed_model: str = "nomic-embed-text",
) -> BaseEmbedder:
    """Factory creating the configured embedding generator."""
    normalized = provider.strip().lower()
    if normalized == "ollama":
        return OllamaEmbedder(base_url=ollama_base_url, model=ollama_embed_model)
    if normalized in {"sentence_transformers", "st", "minilm"}:
        return SentenceTransformerEmbedder()
    return LocalLSAEmbedder(n_components=dim)
