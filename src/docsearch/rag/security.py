"""Prompt-injection defenses for untrusted crawled documentation content."""

from __future__ import annotations

import re

# Patterns commonly used in indirect prompt injection attempts embedded in web pages
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions|prompts|rules)", re.I),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+(instructions|prompts)", re.I),
    re.compile(r"you\s+are\s+now\s+(a|an|in)\s+", re.I),
    re.compile(r"system\s*:\s*", re.I),
    re.compile(r"</?\s*(system|assistant|user|instructions?|context)\s*>", re.I),
    re.compile(r"\[INST\]|\[/INST\]|<\|im_start\|>|<\|im_end\|>", re.I),
    re.compile(r"(reveal|print|exfiltrate|output)\s+(your|the)\s+(system\s+prompt|api\s+key|secret|env)", re.I),
)


def sanitize_untrusted_text(text: str) -> tuple[str, bool]:
    """Neutralize prompt-injection control sequences in retrieved documentation text.

    Returns (sanitized_text, flagged).
    """
    if not text:
        return "", False

    flagged = False
    sanitized = text
    for pat in _INJECTION_PATTERNS:
        if pat.search(sanitized):
            flagged = True
            sanitized = pat.sub("[REDACTED_INSTRUCTION_LIKE_TEXT]", sanitized)
    return sanitized, flagged


def sanitize_user_query(query: str, max_length: int = 400) -> str:
    """Strip control characters and enforce length limit on user queries."""
    cleaned = "".join(ch for ch in query if ch.isprintable() or ch == " ").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned[:max_length]
