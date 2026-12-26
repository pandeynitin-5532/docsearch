"""Frequency-weighted Trie (prefix tree) for fast O(L + m) search autocomplete."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_CLEAN_RE = re.compile(r"\s+")


class _TrieNode:
    __slots__ = ("children", "is_end", "term", "frequency")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.is_end: bool = False
        self.term: str = ""
        self.frequency: int = 0


class AutocompleteTrie:
    """Prefix tree storing documentation headings, API symbols, and frequent search terms."""

    def __init__(self) -> None:
        self._root = _TrieNode()
        self._term_count = 0
        self._entries: dict[str, int] = {}

    @property
    def size(self) -> int:
        return self._term_count

    @staticmethod
    def _normalize(phrase: str) -> str:
        return _CLEAN_RE.sub(" ", phrase.strip().lower())

    def insert(self, phrase: str, weight: int = 1) -> None:
        """Insert or boost a suggestion phrase inside the Trie."""
        norm = self._normalize(phrase)
        if not norm or len(norm) < 2 or len(norm) > 80:
            return
        node = self._root
        for ch in norm:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = _TrieNode()
                node.children[ch] = nxt
            node = nxt
        if not node.is_end:
            node.is_end = True
            node.term = phrase.strip()
            self._term_count += 1
        node.frequency += max(1, weight)
        self._entries[node.term] = node.frequency

    def suggest(self, prefix: str, limit: int = 8) -> list[dict[str, Any]]:
        """Return top-weighted suggestions matching the given prefix."""
        norm = self._normalize(prefix)
        if not norm:
            return []
        node = self._root
        for ch in norm:
            node = node.children.get(ch)
            if node is None:
                return []

        matches: list[tuple[int, str]] = []
        stack: list[_TrieNode] = [node]
        visited = 0
        max_visit = 1500  # Guard against worst-case single-letter traversal cost
        while stack and visited < max_visit:
            curr = stack.pop()
            visited += 1
            if curr.is_end:
                matches.append((curr.frequency, curr.term))
            stack.extend(curr.children.values())

        matches.sort(key=lambda item: (-item[0], len(item[1]), item[1].lower()))
        return [{"term": term, "score": freq} for freq, term in matches[:limit]]

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        target = index_dir / "trie.json"
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._entries, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)

    @classmethod
    def load(cls, index_dir: Path) -> AutocompleteTrie:
        target = index_dir / "trie.json"
        trie = cls()
        if not target.exists():
            return trie
        entries: dict[str, int] = json.loads(target.read_text(encoding="utf-8"))
        for term, weight in entries.items():
            trie.insert(term, weight=int(weight))
        return trie
