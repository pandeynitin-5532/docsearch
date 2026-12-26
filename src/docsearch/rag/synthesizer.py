"""Transparent grounded extractive synthesizer used when Ollama is unavailable."""

from __future__ import annotations

import re
from typing import Any

from docsearch.indexing.text_processing import extract_query_terms_raw
from docsearch.rag.security import sanitize_untrusted_text

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def synthesize_extractive_answer(
    question: str,
    included_sources: list[dict[str, Any]],
    max_bullets: int = 5,
) -> str:
    """Build a strictly grounded extractive summary directly from retrieved doc sentences.

    Clearly cites [S#] and never invents facts outside the retrieved corpus.
    """
    if not included_sources:
        return "I could not find relevant documentation sections matching your query in the indexed corpus."

    query_terms = set(extract_query_terms_raw(question))
    candidates: list[tuple[float, str, str, str]] = []

    for src in included_sources:
        cid = str(src.get("citation_id", "S1"))
        version = str(src.get("version", ""))
        heading = str(src.get("heading", ""))
        raw_text, _ = sanitize_untrusted_text(str(src.get("text", "")))

        # Flatten newlines cleanly for sentence scoring
        flat = re.sub(r"\s+", " ", raw_text).strip()
        sentences = _SENTENCE_SPLIT_RE.split(flat)

        best_sent = ""
        best_score = -1.0
        for sent in sentences:
            s = sent.strip()
            if len(s) < 25 or len(s) > 360:
                continue
            low = s.lower()
            term_hits = sum(1 for t in query_terms if t in low)
            heading_hits = sum(1 for t in query_terms if t in heading.lower())
            # Slight preference for clear, self-contained sentences
            score = term_hits * 2.0 + heading_hits * 0.5 - (0.001 * len(s))
            if score > best_score:
                best_score = score
                best_sent = s

        if not best_sent:
            fallback = flat[:260].rsplit(" ", 1)[0]
            if len(fallback) >= 20:
                best_sent = fallback + ("..." if len(flat) > 260 else "")
                best_score = 0.0

        if best_sent:
            candidates.append((best_score, cid, version, f"**{heading}** (Python {version}): {best_sent} [{cid}]"))

    candidates.sort(key=lambda item: -item[0])
    chosen = candidates[:max_bullets]
    if not chosen:
        return "I retrieved documentation sections, but could not extract a clear summary. Please inspect the cited sources below."

    lines = [
        "Based on the retrieved official Python documentation (extractive grounded summary — start Ollama locally for full LLM synthesis):",
        "",
    ]
    for _, _, _, bullet in chosen:
        lines.append(f"- {bullet}")
    return "\n".join(lines)
