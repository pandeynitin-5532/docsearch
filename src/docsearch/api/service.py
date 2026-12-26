"""Central application service orchestrating indexing, retrieval, RAG, versioning, cache & DB."""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from docsearch.api.cache import TTLLRUCache
from docsearch.autocomplete.trie import AutocompleteTrie
from docsearch.config import Settings
from docsearch.hybrid.rrf import HybridRetriever
from docsearch.indexing.bm25 import BM25Retriever
from docsearch.indexing.inverted_index import InvertedIndex
from docsearch.indexing.text_processing import extract_query_terms_raw
from docsearch.rag.ollama_client import OllamaClient
from docsearch.rag.pipeline import RAGPipeline
from docsearch.rag.security import sanitize_user_query
from docsearch.semantic.embeddings import BaseEmbedder, build_embedder
from docsearch.semantic.vector_store import BaseVectorStore, build_vector_store
from docsearch.storage.database import DocSearchDatabase
from docsearch.versioning.compare import check_feature_availability, compare_versions
from docsearch.versioning.detector import detect_version_intent

logger = logging.getLogger(__name__)


def load_processed_documents(processed_dir: Path) -> list[dict[str, Any]]:
    """Load all crawled JSONL documentation sections across versions."""
    docs: list[dict[str, Any]] = []
    if not processed_dir.exists():
        return docs
    for jsonl in sorted(processed_dir.glob("docs_*.jsonl")):
        with jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    docs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return docs


def build_all_indexes(settings: Settings) -> dict[str, Any]:
    """Build and persist InvertedIndex, dense semantic embeddings, vector store, and Trie."""
    t0 = time.perf_counter()
    docs = load_processed_documents(settings.processed_dir)
    if not docs:
        raise RuntimeError(f"No processed JSONL files found in {settings.processed_dir}. Run scripts/crawl.py first.")

    # 1. Stage 2: Custom inverted index
    t_bm25 = time.perf_counter()
    inv_index = InvertedIndex()
    for doc in docs:
        inv_index.add_document(doc)
    inv_index.finalize()
    inv_index.save(settings.index_dir)
    bm25_build_sec = time.perf_counter() - t_bm25

    # 2. Stage 4: Embeddings + persistent vector store
    t_vec = time.perf_counter()
    embedder = build_embedder(
        provider=settings.embedding_provider,
        dim=settings.embedding_dim,
        ollama_base_url=settings.ollama_base_url,
        ollama_embed_model=settings.ollama_embed_model,
    )
    corpus_texts = [
        f"{d.get('page_title', '')} {d.get('heading', '')} {d.get('text', '')[:2500]}"
        for d in docs
    ]
    embedder.fit(corpus_texts)
    vectors = embedder.embed(corpus_texts)
    if hasattr(embedder, "save"):
        embedder.save(settings.index_dir / "lsa_model.pkl")

    store = build_vector_store(
        backend=settings.vector_store_backend,
        chroma_dir=settings.chroma_dir,
        collection_name=settings.chroma_collection_name,
    )
    store.build(docs, vectors)
    store.save(settings.index_dir)
    vec_build_sec = time.perf_counter() - t_vec

    # 3. Stage 8: Autocomplete Trie seeded from headings, page titles, and key API terms
    t_trie = time.perf_counter()
    trie = AutocompleteTrie()
    for doc in docs:
        heading = str(doc.get("heading", "")).strip()
        page_title = str(doc.get("page_title", "")).strip()
        if heading and len(heading) <= 64:
            trie.insert(heading, weight=3)
        if page_title and len(page_title) <= 64:
            trie.insert(page_title, weight=2)
        for token in extract_query_terms_raw(heading)[:4]:
            if len(token) >= 3:
                trie.insert(token, weight=1)
    # Seed popular Python documentation questions
    for phrase in (
        "pattern matching",
        "match case statement",
        "asyncio TaskGroup",
        "exception groups",
        "tomllib parse TOML",
        "pathlib Path",
        "dataclasses decorator",
        "type parameter syntax",
        "dictionary comprehension",
        "context manager",
        "functools lru_cache",
        "itertools groupby",
        "regular expressions",
        "sqlite3 database",
        "virtual environments",
        "list comprehension",
        "f-string formatting",
        "concurrent futures",
        "unittest mock",
        "json loads dumps",
    ):
        trie.insert(phrase, weight=15)
    trie.save(settings.index_dir)
    trie_build_sec = time.perf_counter() - t_trie

    total_sec = time.perf_counter() - t0
    stats = inv_index.stats()
    stats.update(
        {
            "vector_count": store.count,
            "vector_dim": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
            "embedding_provider": embedder.provider_name,
            "vector_backend": settings.vector_store_backend,
            "trie_terms": trie.size,
            "bm25_build_seconds": round(bm25_build_sec, 3),
            "vector_build_seconds": round(vec_build_sec, 3),
            "trie_build_seconds": round(trie_build_sec, 3),
            "total_build_seconds": round(total_sec, 3),
        }
    )
    (settings.index_dir / "build_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


class SearchEngineService:
    """Singleton-style facade used by FastAPI endpoints."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.RLock()
        self.db = DocSearchDatabase(sqlite_path=settings.sqlite_path, database_url=settings.database_url)
        self.cache = TTLLRUCache(
            max_size=settings.query_cache_size,
            ttl_seconds=settings.query_cache_ttl_seconds,
        )
        self.ollama = OllamaClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
        )
        self.index = InvertedIndex()
        self.bm25 = BM25Retriever(
            self.index,
            k1=settings.bm25_k1,
            b=settings.bm25_b,
            title_boost=settings.bm25_title_boost,
            heading_boost=settings.bm25_heading_boost,
        )
        self.embedder: BaseEmbedder = build_embedder(
            provider=settings.embedding_provider,
            dim=settings.embedding_dim,
            ollama_base_url=settings.ollama_base_url,
            ollama_embed_model=settings.ollama_embed_model,
        )
        self.vector_store: BaseVectorStore = build_vector_store(
            backend=settings.vector_store_backend,
            chroma_dir=settings.chroma_dir,
            collection_name=settings.chroma_collection_name,
        )
        self.hybrid = HybridRetriever(
            bm25=self.bm25,
            embedder=self.embedder,
            vector_store=self.vector_store,
            rrf_k=settings.rrf_k,
            bm25_weight=settings.rrf_bm25_weight,
            vector_weight=settings.rrf_vector_weight,
        )
        self.rag = RAGPipeline(
            retriever=self.hybrid,
            ollama=self.ollama,
            max_context_chars=settings.rag_max_context_chars,
            top_k=settings.rag_top_k,
            min_relevance_score=settings.rag_min_relevance_score,
        )
        self.trie = AutocompleteTrie()
        self.build_stats: dict[str, Any] = {}
        self.load_indexes()

    def load_indexes(self) -> bool:
        """Load persisted indexes if available on disk."""
        bm25_file = self.settings.index_dir / "bm25_index.json"
        if not bm25_file.exists():
            logger.warning("Index files not found in %s; API will serve empty index until built", self.settings.index_dir)
            return False

        with self._lock:
            index = InvertedIndex.load(self.settings.index_dir)
            bm25 = BM25Retriever(
                index,
                k1=self.settings.bm25_k1,
                b=self.settings.bm25_b,
                title_boost=self.settings.bm25_title_boost,
                heading_boost=self.settings.bm25_heading_boost,
            )
            embedder = build_embedder(
                provider=self.settings.embedding_provider,
                dim=self.settings.embedding_dim,
                ollama_base_url=self.settings.ollama_base_url,
                ollama_embed_model=self.settings.ollama_embed_model,
            )
            lsa_path = self.settings.index_dir / "lsa_model.pkl"
            if embedder.provider_name == "local_lsa" and lsa_path.exists():
                embedder.load(lsa_path)

            store = build_vector_store(
                backend=self.settings.vector_store_backend,
                chroma_dir=self.settings.chroma_dir,
                collection_name=self.settings.chroma_collection_name,
            )
            store.load(self.settings.index_dir)

            trie = AutocompleteTrie.load(self.settings.index_dir)
            stats_path = self.settings.index_dir / "build_stats.json"
            build_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

            self.index = index
            self.bm25 = bm25
            self.embedder = embedder
            self.vector_store = store
            self.hybrid = HybridRetriever(
                bm25=bm25,
                embedder=embedder,
                vector_store=store,
                rrf_k=self.settings.rrf_k,
                bm25_weight=self.settings.rrf_bm25_weight,
                vector_weight=self.settings.rrf_vector_weight,
            )
            self.rag = RAGPipeline(
                retriever=self.hybrid,
                ollama=self.ollama,
                max_context_chars=self.settings.rag_max_context_chars,
                top_k=self.settings.rag_top_k,
                min_relevance_score=self.settings.rag_min_relevance_score,
            )
            self.trie = trie
            self.build_stats = build_stats
            self.cache.clear()
            logger.info("Loaded DocSearch index: docs=%d, vocab=%d, vectors=%d", index.total_docs, index.vocab_size, store.count)
            return True

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        version: str = "all",
        category: str = "all",
        top_k: int = 10,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
        record_history: bool = True,
    ) -> dict[str, Any]:
        clean_q = sanitize_user_query(query)
        ver_filter = None if version in ("", "all") else version
        cat_filter = None if category in ("", "all") else category
        cache_key = f"{mode}|{ver_filter}|{cat_filter}|{top_k}|{bm25_weight:.2f}|{vector_weight:.2f}|{clean_q.lower()}"

        cached = self.cache.get(cache_key)
        if cached is not None:
            return {**cached, "cached": True}

        t0 = time.perf_counter()
        with self._lock:
            intent = detect_version_intent(clean_q, sorted(self.index.versions))
            if mode == "bm25":
                raw_results = self.bm25.search(clean_q, top_k=top_k, version=ver_filter, category=cat_filter)
            elif mode == "vector":
                q_vec = self.embedder.embed([clean_q])[0] if clean_q else None
                raw_results = (
                    self.vector_store.search(q_vec, clean_q, top_k=top_k, version=ver_filter, category=cat_filter)
                    if q_vec is not None
                    else []
                )
            else:
                raw_results = self.hybrid.search(
                    clean_q,
                    top_k=top_k,
                    version=ver_filter,
                    category=cat_filter,
                    bm25_weight=bm25_weight,
                    vector_weight=vector_weight,
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        results = [r.to_dict() for r in raw_results]

        # Boost searched term lightly in Trie for adaptive autocomplete
        if clean_q and results:
            self.trie.insert(clean_q, weight=1)

        if record_history and clean_q:
            self.db.record_search(
                query=clean_q,
                mode=mode,
                version=version or "all",
                category=category or "all",
                result_count=len(results),
                latency_ms=latency_ms,
            )

        payload = {
            "query": clean_q,
            "mode": mode,
            "version": version or "all",
            "category": category or "all",
            "total": len(results),
            "latency_ms": latency_ms,
            "cached": False,
            "version_intent": {
                "mentioned_versions": intent.mentioned_versions,
                "is_comparison": intent.is_comparison,
                "is_availability_check": intent.is_availability_check,
                "suggested_filter": intent.suggested_filter,
            },
            "results": results,
        }
        self.cache.set(cache_key, payload)
        return payload

    def ask(
        self,
        question: str,
        version: str = "all",
        category: str = "all",
        top_k: int = 6,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            res = self.rag.answer(
                question=question,
                version=version,
                category=category,
                top_k=top_k,
                use_llm=use_llm,
            )
        return res.to_dict()

    def compare(
        self,
        query: str,
        version_a: str,
        version_b: str,
        doc_path: str | None = None,
    ) -> dict[str, Any]:
        clean_q = sanitize_user_query(query, max_length=300)
        with self._lock:
            comp = compare_versions(
                retriever=self.hybrid,
                query=clean_q,
                version_a=version_a,
                version_b=version_b,
                doc_path=doc_path,
            )
        self.db.record_comparison(
            query=clean_q,
            version_a=version_a,
            version_b=version_b,
            status=comp.status,
            similarity_ratio=comp.similarity_ratio,
        )
        return comp.to_dict()

    def availability(self, feature: str) -> dict[str, Any]:
        clean_q = sanitize_user_query(feature, max_length=200)
        with self._lock:
            versions = sorted(self.index.versions)
            matrix = check_feature_availability(self.hybrid, clean_q, versions)
        return {"feature": clean_q, "versions": matrix}

    def suggest(self, prefix: str, limit: int = 8) -> dict[str, Any]:
        clean = sanitize_user_query(prefix, max_length=80)
        with self._lock:
            suggestions = self.trie.suggest(clean, limit=limit)
        return {"prefix": clean, "suggestions": suggestions}

    def trigger_reindex_async(self) -> str:
        job_id = self.db.create_index_job(status="queued", message="Queued index rebuild")

        def _worker() -> None:
            self.db.update_index_job(job_id, status="running", message="Rebuilding BM25, vector, and Trie indexes...")
            try:
                stats = build_all_indexes(self.settings)
                self.load_indexes()
                self.db.update_index_job(
                    job_id,
                    status="completed",
                    message=f"Indexed {stats['total_docs']} sections in {stats['total_build_seconds']}s",
                    docs_indexed=int(stats["total_docs"]),
                    finished=True,
                )
            except Exception as exc:
                logger.exception("Background reindex job %s failed", job_id)
                self.db.update_index_job(
                    job_id,
                    status="failed",
                    message=f"Rebuild failed: {exc}",
                    finished=True,
                )

        threading.Thread(target=_worker, daemon=True).start()
        return job_id

    def get_metrics(self) -> dict[str, Any]:
        eval_path = self.settings.reports_dir / "search_eval_latest.json"
        rag_path = self.settings.reports_dir / "rag_eval_latest.json"
        bench_path = self.settings.reports_dir / "benchmark_latest.json"
        eval_report = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None
        rag_report = json.loads(rag_path.read_text(encoding="utf-8")) if rag_path.exists() else None
        bench_report = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else None
        return {
            "index": self.index.stats(),
            "build": self.build_stats,
            "cache": self.cache.stats(),
            "evaluation": eval_report,
            "rag_evaluation": rag_report,
            "benchmark": bench_report,
        }
