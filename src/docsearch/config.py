"""Centralized configuration management loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


def _resolve_dir(name: str, default_rel: str) -> Path:
    raw = os.getenv(name, default_rel).strip() or default_rel
    path = Path(raw)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for DocSearch."""

    app_name: str = field(default_factory=lambda: os.getenv("APP_NAME", "DocSearch"))
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    data_dir: Path = field(default_factory=lambda: _resolve_dir("DATA_DIR", "data"))
    eval_dir: Path = field(default_factory=lambda: _resolve_dir("EVAL_DIR", "eval"))

    # Crawler (Stage 1)
    crawl_versions: list[str] = field(
        default_factory=lambda: _env_list("CRAWL_VERSIONS", ["3.11", "3.12", "3.13"])
    )
    crawl_max_pages_per_version: int = field(
        default_factory=lambda: _env_int("CRAWL_MAX_PAGES_PER_VERSION", 60)
    )
    crawl_rate_limit_seconds: float = field(
        default_factory=lambda: _env_float("CRAWL_RATE_LIMIT_SECONDS", 0.15)
    )
    crawl_timeout_seconds: int = field(
        default_factory=lambda: _env_int("CRAWL_TIMEOUT_SECONDS", 15)
    )
    crawl_max_retries: int = field(default_factory=lambda: _env_int("CRAWL_MAX_RETRIES", 3))
    crawl_user_agent: str = field(
        default_factory=lambda: os.getenv(
            "CRAWL_USER_AGENT",
            "DocSearchBot/1.0 (educational documentation search engine)",
        )
    )

    # BM25 (Stage 2)
    bm25_k1: float = field(default_factory=lambda: _env_float("BM25_K1", 1.5))
    bm25_b: float = field(default_factory=lambda: _env_float("BM25_B", 0.75))
    bm25_title_boost: float = field(default_factory=lambda: _env_float("BM25_TITLE_BOOST", 3.0))
    bm25_heading_boost: float = field(default_factory=lambda: _env_float("BM25_HEADING_BOOST", 2.0))

    # Semantic search (Stage 4)
    embedding_provider: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "local_lsa")
    )
    embedding_dim: int = field(default_factory=lambda: _env_int("EMBEDDING_DIM", 256))
    vector_store_backend: str = field(
        default_factory=lambda: os.getenv("VECTOR_STORE_BACKEND", "numpy")
    )
    chroma_collection_name: str = field(
        default_factory=lambda: os.getenv("CHROMA_COLLECTION_NAME", "docsearch_python_docs")
    )

    # Hybrid RRF (Stage 5)
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    rrf_bm25_weight: float = field(default_factory=lambda: _env_float("RRF_BM25_WEIGHT", 1.0))
    rrf_vector_weight: float = field(default_factory=lambda: _env_float("RRF_VECTOR_WEIGHT", 1.0))

    # RAG / Ollama (Stage 6)
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    )
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2"))
    ollama_embed_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    )
    ollama_timeout_seconds: int = field(
        default_factory=lambda: _env_int("OLLAMA_TIMEOUT_SECONDS", 45)
    )
    rag_max_context_chars: int = field(
        default_factory=lambda: _env_int("RAG_MAX_CONTEXT_CHARS", 9000)
    )
    rag_top_k: int = field(default_factory=lambda: _env_int("RAG_TOP_K", 6))
    rag_min_relevance_score: float = field(
        default_factory=lambda: _env_float("RAG_MIN_RELEVANCE_SCORE", 0.01)
    )

    # Storage & API (Stage 9)
    database_url: str = field(
        default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///data/docsearch.db")
    )
    cors_origins: list[str] = field(
        default_factory=lambda: _env_list(
            "CORS_ORIGINS",
            [
                "http://localhost:5173",
                "http://127.0.0.1:5173",
                "http://localhost:3000",
                "http://127.0.0.1:3000",
            ],
        )
    )
    api_rate_limit_per_minute: int = field(
        default_factory=lambda: _env_int("API_RATE_LIMIT_PER_MINUTE", 60)
    )
    query_cache_size: int = field(default_factory=lambda: _env_int("QUERY_CACHE_SIZE", 256))
    query_cache_ttl_seconds: int = field(
        default_factory=lambda: _env_int("QUERY_CACHE_TTL_SECONDS", 300)
    )

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def crawl_state_dir(self) -> Path:
        return self.data_dir / "crawl_state"

    @property
    def reports_dir(self) -> Path:
        return self.eval_dir / "reports"

    @property
    def sqlite_path(self) -> Path:
        if self.database_url.startswith("sqlite:///"):
            raw_path = self.database_url.removeprefix("sqlite:///")
            p = Path(raw_path)
            return p if p.is_absolute() else PROJECT_ROOT / p
        return self.data_dir / "docsearch.db"


def get_settings() -> Settings:
    """Return a fresh Settings instance based on current environment."""
    return Settings()
