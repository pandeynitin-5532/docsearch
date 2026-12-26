"""Sliding-window in-memory rate limiter for API endpoint protection."""

from __future__ import annotations

import threading
import time
from collections import deque


class SlidingWindowRateLimiter:
    """Enforces max requests per client key within a rolling 60-second window."""

    def __init__(self, max_per_minute: int = 60, window_seconds: float = 60.0) -> None:
        self.max_per_minute = max(1, max_per_minute)
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_key: str) -> tuple[bool, int]:
        """Return (allowed, remaining_quota)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._buckets.get(client_key)
            if dq is None:
                dq = deque()
                self._buckets[client_key] = dq
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.max_per_minute:
                return False, 0
            dq.append(now)
            return True, self.max_per_minute - len(dq)
