"""Citation verification ensuring zero fabricated or untraceable documentation citations."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

_CITATION_MARKER_RE = re.compile(r"\[(S\d+)\]")


@dataclass
class Citation:
    citation_id: str
    doc_id: str
    version: str
    page_title: str
    heading: str
    url: str
    doc_path: str
    cited_in_answer: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_citations(
    answer_text: str,
    included_sources: list[dict[str, Any]],
) -> tuple[list[Citation], list[str]]:
    """Cross-check every [S#] marker in the answer against the actual retrieved sources.

    Returns (verified_citations, invalid_markers_found).
    """
    valid_map: dict[str, dict[str, Any]] = {
        str(src["citation_id"]): src for src in included_sources if src.get("citation_id")
    }
    referenced_ids = _CITATION_MARKER_RE.findall(answer_text)
    referenced_set = set(referenced_ids)
    invalid = sorted({marker for marker in referenced_set if marker not in valid_map})

    citations: list[Citation] = []
    for src in included_sources:
        cid = str(src.get("citation_id", ""))
        if not cid:
            continue
        citations.append(
            Citation(
                citation_id=cid,
                doc_id=str(src.get("doc_id", "")),
                version=str(src.get("version", "")),
                page_title=str(src.get("page_title", "")),
                heading=str(src.get("heading", "")),
                url=str(src.get("url", "")),
                doc_path=str(src.get("doc_path", "")),
                cited_in_answer=cid in referenced_set,
            )
        )
    return citations, invalid
