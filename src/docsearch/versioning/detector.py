"""Detects explicit Python version references and comparison intent in natural queries."""

from __future__ import annotations

import re
from dataclasses import dataclass

_VERSION_RE = re.compile(r"\b(?:python\s+)?(3\.(?:[89]|1[0-4]))\b", re.I)
_COMPARE_RE = re.compile(
    r"\b(compare|difference|differences|diff|changed?|changes|between|vs\.?|versus|new in|added in|deprecated in)\b",
    re.I,
)
_AVAIL_RE = re.compile(
    r"\b(available in|supported in|exist in|exists in|introduced in|added in|work in)\b",
    re.I,
)


@dataclass
class VersionIntent:
    mentioned_versions: list[str]
    is_comparison: bool
    is_availability_check: bool
    suggested_filter: str | None


def detect_version_intent(query: str, available_versions: list[str]) -> VersionIntent:
    """Inspect a query for version filters, comparisons, or availability questions."""
    matches = _VERSION_RE.findall(query)
    unique_versions = list(dict.fromkeys(matches))
    in_corpus = [v for v in unique_versions if v in available_versions]
    is_compare = bool(_COMPARE_RE.search(query)) and len(unique_versions) >= 2
    is_avail = bool(_AVAIL_RE.search(query)) and len(unique_versions) >= 1

    suggested: str | None = None
    if len(in_corpus) == 1 and not is_compare:
        suggested = in_corpus[0]

    return VersionIntent(
        mentioned_versions=unique_versions,
        is_comparison=is_compare,
        is_availability_check=is_avail,
        suggested_filter=suggested,
    )
