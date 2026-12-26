"""Text cleaning, code-aware tokenization, stop-word removal, normalization, and stemming."""

from __future__ import annotations

import re

# Stop words carefully excluding Python-meaningful keywords like match, case, async, await, yield, except, try, with.
STOP_WORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "done",
        "during",
        "each",
        "either",
        "few",
        "for",
        "from",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "may",
        "me",
        "might",
        "more",
        "most",
        "must",
        "my",
        "no",
        "nor",
        "not",
        "of",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "own",
        "same",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "would",
        "you",
        "your",
    }
)

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.]*|[0-9]+(?:\.[0-9]+)+")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_VOWELS = frozenset("aeiou")

_STEP_SUFFIXES: tuple[tuple[str, str, int], ...] = (
    ("ational", "ate", 5),
    ("ization", "ize", 5),
    ("fulness", "ful", 4),
    ("ousness", "ous", 4),
    ("iveness", "ive", 4),
    ("biliti", "ble", 4),
    ("ication", "icate", 5),
    ("ation", "ate", 4),
    ("ement", "", 4),
    ("ment", "", 4),
    ("ness", "", 4),
    ("able", "", 4),
    ("ible", "", 4),
    ("ance", "", 4),
    ("ence", "", 4),
    ("ism", "", 4),
    ("ity", "", 4),
    ("ize", "", 4),
    ("ise", "", 4),
    ("ing", "", 3),
    ("ers", "", 3),
    ("ies", "y", 3),
    ("ied", "y", 3),
    ("ion", "", 4),
    ("ful", "", 4),
    ("ous", "", 4),
    ("ive", "", 4),
    ("al", "", 4),
    ("er", "", 4),
    ("ly", "", 4),
    ("ed", "", 3),
    ("es", "", 3),
)


def _has_vowel(word: str) -> bool:
    return any(ch in _VOWELS for ch in word)


def stem(word: str) -> str:
    """Lightweight Porter-inspired suffix stemmer implemented in pure Python."""
    w = word.lower()
    if len(w) <= 3 or "." in w or "_" in w or any(ch.isdigit() for ch in w):
        return w

    # Plurals
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    elif w.endswith("ss"):
        return w
    elif w.endswith("s") and len(w) > 3:
        w = w[:-1]

    # Single controlled derivational/inflectional pass
    for suffix, replacement, min_stem_len in _STEP_SUFFIXES:
        if w.endswith(suffix):
            base = w[: -len(suffix)]
            if len(base) >= min_stem_len and _has_vowel(base):
                w = base + replacement
                break

    # Collapse doubled trailing consonants from stripping -ing / -ed (e.g. "runn" -> "run")
    if len(w) >= 3 and w[-1] == w[-2] and w[-1] not in "lsz":
        w = w[:-1]

    # Trim trailing silent 'e' on longer stems consistently
    if len(w) > 4 and w.endswith("e") and w[-2] not in _VOWELS:
        w = w[:-1]

    return w


def normalize_term(token: str) -> str:
    """Lowercase and strip surrounding punctuation from a token."""
    return token.strip("._").lower()


def clean_text(text: str) -> str:
    """Normalize whitespace and drop non-printable control characters."""
    if not text:
        return ""
    cleaned = "".join(ch if ch.isprintable() or ch in "\n\t" else " " for ch in text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _expand_identifier(raw: str) -> list[str]:
    """Emit full identifier plus component sub-tokens for dotted/snake/CamelCase names."""
    parts: list[str] = []
    norm = normalize_term(raw)
    if norm:
        parts.append(norm)

    if "." in raw:
        for seg in raw.split("."):
            seg_norm = normalize_term(seg)
            if seg_norm and seg_norm != norm:
                parts.append(seg_norm)
            if "_" in seg or _CAMEL_RE.search(seg):
                for sub in _split_compound(seg):
                    if sub and sub != norm:
                        parts.append(sub)
    elif "_" in raw or _CAMEL_RE.search(raw):
        for sub in _split_compound(raw):
            if sub and sub != norm:
                parts.append(sub)
    return parts


def _split_compound(token: str) -> list[str]:
    out: list[str] = []
    for piece in token.split("_"):
        if not piece:
            continue
        for camel_part in _CAMEL_RE.split(piece):
            low = normalize_term(camel_part)
            if low:
                out.append(low)
    return out


def tokenize(
    text: str,
    remove_stop_words: bool = True,
    apply_stemming: bool = True,
) -> list[str]:
    """Tokenize text into normalized, optionally stop-word-filtered and stemmed terms."""
    cleaned = clean_text(text)
    if not cleaned:
        return []

    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(cleaned):
        raw = match.group(0)
        expanded = _expand_identifier(raw)
        # Preserve original order without exploding duplicate sub-tokens per match
        seen_local: set[str] = set()
        for piece in expanded:
            if len(piece) <= 1 and not piece.isdigit():
                continue
            if remove_stop_words and piece in STOP_WORDS:
                continue
            final = stem(piece) if apply_stemming else piece
            if not final:
                continue
            if final in seen_local:
                continue
            seen_local.add(final)
            tokens.append(final)
    return tokens


def extract_query_terms_raw(query: str) -> list[str]:
    """Return lowercase non-stopword raw tokens for exact snippet highlighting."""
    cleaned = clean_text(query)
    raw_terms: list[str] = []
    seen: set[str] = set()
    for match in _TOKEN_RE.finditer(cleaned):
        norm = normalize_term(match.group(0))
        if len(norm) <= 1 or norm in STOP_WORDS:
            continue
        if norm not in seen:
            seen.add(norm)
            raw_terms.append(norm)
        for piece in _expand_identifier(match.group(0)):
            if len(piece) <= 1 or piece in STOP_WORDS or piece in seen:
                continue
            seen.add(piece)
            raw_terms.append(piece)
    return raw_terms
