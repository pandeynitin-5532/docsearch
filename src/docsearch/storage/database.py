"""Relational database layer for search history, indexing jobs, and saved comparisons.

Uses SQLite by default for zero-config local execution and supports PostgreSQL DSNs
(via psycopg) when DATABASE_URL starts with postgresql:// or postgres://.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger(__name__)


class DocSearchDatabase:
    """Thread-safe relational store with parameterized queries."""

    def __init__(self, sqlite_path: Path, database_url: str = "") -> None:
        self.sqlite_path = sqlite_path
        self.database_url = database_url
        self._lock = threading.Lock()
        self._use_postgres = database_url.startswith(("postgresql://", "postgres://"))
        if self._use_postgres:
            logger.info("PostgreSQL DSN configured; verifying psycopg driver availability")
            try:
                import psycopg  # type: ignore # noqa: F401
            except ImportError:
                logger.warning("psycopg not installed; falling back to SQLite at %s", sqlite_path)
                self._use_postgres = False
        self.init_schema()

    @contextmanager
    def _sqlite_conn(self) -> Iterator[sqlite3.Connection]:
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.sqlite_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @contextmanager
    def _pg_conn(self) -> Iterator[Any]:
        import psycopg  # type: ignore

        conn = psycopg.connect(self.database_url)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._lock:
            if self._use_postgres:
                with self._pg_conn() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            CREATE TABLE IF NOT EXISTS search_history (
                                id TEXT PRIMARY KEY,
                                query TEXT NOT NULL,
                                mode TEXT NOT NULL,
                                version TEXT NOT NULL,
                                category TEXT NOT NULL,
                                result_count INTEGER NOT NULL,
                                latency_ms DOUBLE PRECISION NOT NULL,
                                created_at TEXT NOT NULL
                            );
                            CREATE TABLE IF NOT EXISTS index_jobs (
                                id TEXT PRIMARY KEY,
                                status TEXT NOT NULL,
                                message TEXT NOT NULL,
                                started_at TEXT NOT NULL,
                                finished_at TEXT,
                                docs_indexed INTEGER DEFAULT 0
                            );
                            CREATE TABLE IF NOT EXISTS saved_comparisons (
                                id TEXT PRIMARY KEY,
                                query TEXT NOT NULL,
                                version_a TEXT NOT NULL,
                                version_b TEXT NOT NULL,
                                status TEXT NOT NULL,
                                similarity_ratio DOUBLE PRECISION NOT NULL,
                                created_at TEXT NOT NULL
                            );
                            """
                        )
            else:
                with self._sqlite_conn() as conn:
                    conn.executescript(
                        """
                        PRAGMA journal_mode=WAL;
                        CREATE TABLE IF NOT EXISTS search_history (
                            id TEXT PRIMARY KEY,
                            query TEXT NOT NULL,
                            mode TEXT NOT NULL,
                            version TEXT NOT NULL,
                            category TEXT NOT NULL,
                            result_count INTEGER NOT NULL,
                            latency_ms REAL NOT NULL,
                            created_at TEXT NOT NULL
                        );
                        CREATE INDEX IF NOT EXISTS idx_history_created ON search_history(created_at DESC);

                        CREATE TABLE IF NOT EXISTS index_jobs (
                            id TEXT PRIMARY KEY,
                            status TEXT NOT NULL,
                            message TEXT NOT NULL,
                            started_at TEXT NOT NULL,
                            finished_at TEXT,
                            docs_indexed INTEGER DEFAULT 0
                        );

                        CREATE TABLE IF NOT EXISTS saved_comparisons (
                            id TEXT PRIMARY KEY,
                            query TEXT NOT NULL,
                            version_a TEXT NOT NULL,
                            version_b TEXT NOT NULL,
                            status TEXT NOT NULL,
                            similarity_ratio REAL NOT NULL,
                            created_at TEXT NOT NULL
                        );
                        """
                    )

    def record_search(
        self,
        query: str,
        mode: str,
        version: str,
        category: str,
        result_count: int,
        latency_ms: float,
    ) -> str:
        rec_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            if self._use_postgres:
                with self._pg_conn() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "INSERT INTO search_history (id, query, mode, version, category, result_count, latency_ms, created_at) "
                            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                            (rec_id, query, mode, version, category, result_count, latency_ms, now),
                        )
            else:
                with self._sqlite_conn() as conn:
                    conn.execute(
                        "INSERT INTO search_history (id, query, mode, version, category, result_count, latency_ms, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (rec_id, query, mode, version, category, result_count, latency_ms, now),
                    )
        return rec_id

    def get_history(self, limit: int = 25) -> list[dict[str, Any]]:
        safe_limit = max(1, min(limit, 100))
        with self._lock:
            if self._use_postgres:
                with self._pg_conn() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT id, query, mode, version, category, result_count, latency_ms, created_at "
                            "FROM search_history ORDER BY created_at DESC LIMIT %s",
                            (safe_limit,),
                        )
                        cols = [d[0] for d in cur.description]
                        return [dict(zip(cols, row)) for row in cur.fetchall()]
            with self._sqlite_conn() as conn:
                rows = conn.execute(
                    "SELECT id, query, mode, version, category, result_count, latency_ms, created_at "
                    "FROM search_history ORDER BY created_at DESC LIMIT ?",
                    (safe_limit,),
                ).fetchall()
                return [dict(r) for r in rows]

    def clear_history(self) -> int:
        with self._lock:
            if self._use_postgres:
                with self._pg_conn() as conn:
                    with conn.cursor() as cur:
                        cur.execute("DELETE FROM search_history")
                        return int(cur.rowcount)
            with self._sqlite_conn() as conn:
                cur = conn.execute("DELETE FROM search_history")
                return int(cur.rowcount)

    def create_index_job(self, status: str = "queued", message: str = "Job queued") -> str:
        job_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            if self._use_postgres:
                with self._pg_conn() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "INSERT INTO index_jobs (id, status, message, started_at, docs_indexed) VALUES (%s, %s, %s, %s, 0)",
                            (job_id, status, message, now),
                        )
            else:
                with self._sqlite_conn() as conn:
                    conn.execute(
                        "INSERT INTO index_jobs (id, status, message, started_at, docs_indexed) VALUES (?, ?, ?, ?, 0)",
                        (job_id, status, message, now),
                    )
        return job_id

    def update_index_job(
        self,
        job_id: str,
        status: str,
        message: str,
        docs_indexed: int = 0,
        finished: bool = False,
    ) -> None:
        fin = datetime.now(timezone.utc).isoformat() if finished else None
        with self._lock:
            if self._use_postgres:
                with self._pg_conn() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "UPDATE index_jobs SET status=%s, message=%s, docs_indexed=%s, finished_at=COALESCE(%s, finished_at) WHERE id=%s",
                            (status, message, docs_indexed, fin, job_id),
                        )
            else:
                with self._sqlite_conn() as conn:
                    conn.execute(
                        "UPDATE index_jobs SET status=?, message=?, docs_indexed=?, finished_at=COALESCE(?, finished_at) WHERE id=?",
                        (status, message, docs_indexed, fin, job_id),
                    )

    def get_index_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            if self._use_postgres:
                with self._pg_conn() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "SELECT id, status, message, started_at, finished_at, docs_indexed FROM index_jobs WHERE id=%s",
                            (job_id,),
                        )
                        row = cur.fetchone()
                        if not row:
                            return None
                        cols = [d[0] for d in cur.description]
                        return dict(zip(cols, row))
            with self._sqlite_conn() as conn:
                row = conn.execute(
                    "SELECT id, status, message, started_at, finished_at, docs_indexed FROM index_jobs WHERE id=?",
                    (job_id,),
                ).fetchone()
                return dict(row) if row else None

    def record_comparison(
        self,
        query: str,
        version_a: str,
        version_b: str,
        status: str,
        similarity_ratio: float,
    ) -> None:
        rec_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            if self._use_postgres:
                with self._pg_conn() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            "INSERT INTO saved_comparisons (id, query, version_a, version_b, status, similarity_ratio, created_at) "
                            "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                            (rec_id, query, version_a, version_b, status, similarity_ratio, now),
                        )
            else:
                with self._sqlite_conn() as conn:
                    conn.execute(
                        "INSERT INTO saved_comparisons (id, query, version_a, version_b, status, similarity_ratio, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (rec_id, query, version_a, version_b, status, similarity_ratio, now),
                    )
