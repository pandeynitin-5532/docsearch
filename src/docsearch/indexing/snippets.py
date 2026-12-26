"""Safe query-focused snippet extraction and term-highlighting helpers."""

from __future__ import annotations

import re

from docsearch.indexing.text_processing import extract_query_terms_raw


def find_highlight_terms(query: str) -> list[str]:
    """Return safe literal terms to highlight on the client without HTML injection."""
    return extract_query_terms_raw(query)


def build_snippet(text: str, query: str, max_chars: int = 260) -> str:
    """Extract the most informative window around matched query terms."""
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_chars:
        return clean

    terms = extract_query_terms_raw(query)
    lower = clean.lower()

    best_pos = 0
    best_hits = -1
    step = 40
    for start in range(0, max(1, len(clean) - max_chars + 1), step):
        window = lower[start : start + max_chars]
        hits = sum(1 for t in terms if t in window)
        if hits > best_hits:
            best_hits = hits
            best_pos = start

    if best_hits <= 0:
        snippet = clean[:max_chars].rsplit(" ", 1)[0]
        return snippet + "..."

    # Snap start to word boundary
    if best_pos > 0:
        space = clean.rfind(" ", max(0, best_pos - 25), best_pos + 1)
        if space != -1:
            best_pos = space + 1

    end = min(len(clean), best_pos + max_chars)
    if end < len(clean):
        space = clean.rfind(" ", best_pos + max_chars // 2, end)
        if space != -1:
            end = space

    prefix = "..." if best_pos > 0 else ""
    suffix = "..." if end < len(clean) else ""
    return f"{prefix}{clean[best_pos:end].strip()}{suffix}"
