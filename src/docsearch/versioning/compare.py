"""Side-by-side documentation diffing and cross-version feature availability checker."""

from __future__ import annotations

import difflib
from dataclasses import asdict, dataclass, field
from typing import Any

from docsearch.hybrid.rrf import HybridRetriever


@dataclass
class VersionSide:
    version: str
    found: bool
    doc_id: str | None = None
    doc_path: str | None = None
    page_title: str | None = None
    heading: str | None = None
    url: str | None = None
    text: str = ""
    score: float = 0.0
    word_count: int = 0


@dataclass
class VersionComparison:
    query: str
    version_a: str
    version_b: str
    side_a: VersionSide
    side_b: VersionSide
    similarity_ratio: float
    status: str  # "unchanged" | "modified" | "only_in_a" | "only_in_b" | "not_found"
    unified_diff: list[str] = field(default_factory=list)
    added_lines: list[str] = field(default_factory=list)
    removed_lines: list[str] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _best_section_for_version(
    retriever: HybridRetriever,
    query: str,
    version: str,
    doc_path: str | None = None,
) -> VersionSide:
    hits = retriever.search(query=query, top_k=5, version=version, doc_path=doc_path)
    if not hits:
        return VersionSide(version=version, found=False)
    top = hits[0]
    return VersionSide(
        version=version,
        found=True,
        doc_id=top.doc_id,
        doc_path=top.doc_path,
        page_title=top.page_title,
        heading=top.heading,
        url=top.url,
        text=top.text,
        score=top.score,
        word_count=len(top.text.split()),
    )


def _sentence_lines(text: str) -> list[str]:
    lines: list[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if s:
            lines.append(s)
    return lines


def compare_versions(
    retriever: HybridRetriever,
    query: str,
    version_a: str,
    version_b: str,
    doc_path: str | None = None,
    max_diff_lines: int = 80,
) -> VersionComparison:
    """Retrieve matching sections from two Python doc versions and compute verified textual diffs."""
    side_a = _best_section_for_version(retriever, query, version_a, doc_path=doc_path)

    # Align on the same doc_path when found to avoid misleading cross-page comparisons
    target_path = doc_path or (side_a.doc_path if side_a.found else None)
    side_b = _best_section_for_version(retriever, query, version_b, doc_path=target_path)
    if not side_b.found and target_path and not doc_path:
        # Retry across whole version_b in case page was moved/renamed/added
        side_b = _best_section_for_version(retriever, query, version_b, doc_path=None)

    if not side_a.found and not side_b.found:
        return VersionComparison(
            query=query,
            version_a=version_a,
            version_b=version_b,
            side_a=side_a,
            side_b=side_b,
            similarity_ratio=0.0,
            status="not_found",
            summary=f"No documentation matched '{query}' in either Python {version_a} or Python {version_b}.",
        )

    if side_a.found and not side_b.found:
        return VersionComparison(
            query=query,
            version_a=version_a,
            version_b=version_b,
            side_a=side_a,
            side_b=side_b,
            similarity_ratio=0.0,
            status="only_in_a",
            summary=f"Matching section found in Python {version_a} ({side_a.doc_path}), but not in Python {version_b}.",
        )

    if side_b.found and not side_a.found:
        return VersionComparison(
            query=query,
            version_a=version_a,
            version_b=version_b,
            side_a=side_a,
            side_b=side_b,
            similarity_ratio=0.0,
            status="only_in_b",
            summary=f"Matching section found in Python {version_b} ({side_b.doc_path}), but not in Python {version_a}.",
        )

    lines_a = _sentence_lines(side_a.text)
    lines_b = _sentence_lines(side_b.text)
    ratio = difflib.SequenceMatcher(None, side_a.text, side_b.text).ratio()

    raw_diff = list(
        difflib.unified_diff(
            lines_a,
            lines_b,
            fromfile=f"Python {version_a} ({side_a.doc_path})",
            tofile=f"Python {version_b} ({side_b.doc_path})",
            lineterm="",
            n=2,
        )
    )
    diff_lines = raw_diff[:max_diff_lines]
    added = [ln[1:].strip() for ln in raw_diff if ln.startswith("+") and not ln.startswith("+++")][:15]
    removed = [ln[1:].strip() for ln in raw_diff if ln.startswith("-") and not ln.startswith("---")][:15]

    if ratio >= 0.995:
        status = "unchanged"
        summary = (
            f"Documentation for '{side_a.heading}' is essentially unchanged between "
            f"Python {version_a} and Python {version_b} ({ratio * 100:.1f}% text similarity)."
        )
    else:
        status = "modified"
        summary = (
            f"Detected documentation changes between Python {version_a} and Python {version_b} "
            f"({ratio * 100:.1f}% similarity; {len(added)} added line(s), {len(removed)} removed line(s))."
        )

    return VersionComparison(
        query=query,
        version_a=version_a,
        version_b=version_b,
        side_a=side_a,
        side_b=side_b,
        similarity_ratio=round(ratio, 4),
        status=status,
        unified_diff=diff_lines,
        added_lines=added,
        removed_lines=removed,
        summary=summary,
    )


def check_feature_availability(
    retriever: HybridRetriever,
    feature_query: str,
    versions: list[str],
    min_bm25_coverage: float = 0.5,
) -> list[dict[str, Any]]:
    """Check whether indexed documentation references a feature in each Python version."""
    availability: list[dict[str, Any]] = []
    for ver in sorted(versions):
        hits = retriever.bm25.search(query=feature_query, top_k=3, version=ver)
        if not hits:
            availability.append(
                {
                    "version": ver,
                    "documented": False,
                    "confidence": "none",
                    "top_score": 0.0,
                    "heading": None,
                    "url": None,
                    "doc_path": None,
                }
            )
            continue

        top = hits[0]
        coverage = float(top.explanation.get("query_coverage", 0.0))
        documented = coverage >= min_bm25_coverage and top.score >= 3.0
        confidence = (
            "high" if (coverage >= 0.99 and top.score >= 8.0)
            else "medium" if documented
            else "low"
        )
        availability.append(
            {
                "version": ver,
                "documented": documented,
                "confidence": confidence,
                "query_coverage": coverage,
                "top_score": round(top.score, 3),
                "heading": top.heading,
                "url": top.url,
                "doc_path": top.doc_path,
            }
        )
    return availability
