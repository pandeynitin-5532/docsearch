"""Persistent crawl state for safe interruption and resume."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path


class CrawlState:
    """Stores BFS queue, visited set, and failed URLs on disk as JSON."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.queue: deque[str] = deque()
        self.queued: set[str] = set()
        self.visited: set[str] = set()
        self.failed: dict[str, str] = {}
        self.sections_count: int = 0

    def load(self) -> bool:
        if not self.path.exists():
            return False
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.queue = deque(data.get("queue", []))
        self.queued = set(self.queue)
        self.visited = set(data.get("visited", []))
        self.failed = dict(data.get("failed", {}))
        self.sections_count = int(data.get("sections_count", 0))
        return True

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        payload = {
            "queue": list(self.queue),
            "visited": sorted(self.visited),
            "failed": self.failed,
            "sections_count": self.sections_count,
        }
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def enqueue(self, url: str) -> bool:
        if url in self.visited or url in self.queued:
            return False
        self.queue.append(url)
        self.queued.add(url)
        return True

    def pop(self) -> str | None:
        if not self.queue:
            return None
        url = self.queue.popleft()
        self.queued.discard(url)
        return url

    def mark_visited(self, url: str) -> None:
        self.visited.add(url)

    def mark_failed(self, url: str, error: str) -> None:
        self.visited.add(url)
        self.failed[url] = error
