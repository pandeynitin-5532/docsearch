"""HTML parser extracting structured sections, headings, code blocks, and links from Sphinx Python docs."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from bs4 import BeautifulSoup, Tag

from docsearch.crawler.url_utils import is_allowed_doc_url, normalize_url, relative_doc_path

_WHITESPACE_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_PERMALINK_CHARS = "¶\uf0c1"


@dataclass
class DocSection:
    """Single searchable documentation section with full provenance metadata."""

    doc_id: str
    version: str
    url: str
    page_url: str
    doc_path: str
    page_title: str
    heading: str
    heading_path: list[str]
    anchor: str
    text: str
    code_blocks: list[str] = field(default_factory=list)
    category: str = "general"
    char_count: int = 0
    word_count: int = 0
    content_hash: str = ""
    crawled_at: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _clean_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    for ch in _PERMALINK_CHARS:
        text = text.replace(ch, "")
    lines = [_WHITESPACE_RE.sub(" ", line).strip() for line in text.splitlines()]
    joined = "\n".join(line for line in lines if line)
    return _MULTI_NEWLINE_RE.sub("\n\n", joined).strip()


def _infer_category(doc_path: str) -> str:
    first = doc_path.split("/", 1)[0].lower()
    if first in {"library", "tutorial", "reference", "whatsnew", "howto", "using", "faq", "glossary"}:
        return first
    return "general"


def _make_doc_id(version: str, doc_path: str, anchor: str, idx: int) -> str:
    key = f"{version}:{doc_path}#{anchor or f'sec-{idx}'}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    safe_ver = version.replace(".", "_")
    return f"py{safe_ver}_{digest}"


def _extract_heading_text(tag: Tag) -> str:
    copy = BeautifulSoup(str(tag), "lxml")
    for link in copy.select("a.headerlink, a.reference.internal span.viewcode-link"):
        link.decompose()
    return _clean_text(copy.get_text(" "))


def _extract_direct_content(section: Tag) -> tuple[str, list[str]]:
    """Extract prose text and code blocks belonging directly to this <section>, excluding nested subsections."""
    text_parts: list[str] = []
    code_blocks: list[str] = []

    for child in section.children:
        if not isinstance(child, Tag):
            continue
        if child.name in {"section", "div"} and child.name == "section":
            continue
        if child.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            continue
        if child.name == "div" and "toctree-wrapper" in (child.get("class") or []):
            continue
        if child.name == "div" and child.get("id") and child.find("section", recursive=False):
            continue

        # Capture code blocks cleanly
        if child.name == "div" and any(c.startswith("highlight-") for c in (child.get("class") or [])):
            pre = child.find("pre")
            if pre:
                code = pre.get_text().strip("\n")
                if code:
                    code_blocks.append(code[:2000])
                    text_parts.append(code)
            continue

        # Skip nested sections embedded inside wrapper divs
        if child.find("section"):
            for sub in child.children:
                if isinstance(sub, Tag) and sub.name != "section":
                    txt = _clean_text(sub.get_text(" "))
                    if txt:
                        text_parts.append(txt)
            continue

        # Sphinx <dl> definitions (functions, methods, classes) are super valuable!
        if child.name == "dl":
            for dt in child.find_all("dt", recursive=False):
                dt_copy = BeautifulSoup(str(dt), "lxml")
                for a in dt_copy.select("a.headerlink"):
                    a.decompose()
                sig = _clean_text(dt_copy.get_text(" "))
                if sig:
                    text_parts.append(sig)
            for dd in child.find_all("dd", recursive=False):
                for pre in dd.find_all("pre"):
                    code = pre.get_text().strip("\n")
                    if code:
                        code_blocks.append(code[:2000])
                dd_text = _clean_text(dd.get_text(" "))
                if dd_text:
                    text_parts.append(dd_text)
            continue

        for pre in child.find_all("pre"):
            code = pre.get_text().strip("\n")
            if code:
                code_blocks.append(code[:2000])

        txt = _clean_text(child.get_text(" "))
        if txt:
            text_parts.append(txt)

    combined = _clean_text("\n\n".join(text_parts))
    # Cap overly massive single sections while keeping content readable
    if len(combined) > 6000:
        combined = combined[:6000].rsplit(" ", 1)[0] + " ..."
    return combined, code_blocks[:6]


def parse_doc_page(
    html: str,
    page_url: str,
    version: str,
    max_sections_per_page: int = 80,
) -> tuple[list[DocSection], list[str]]:
    """Parse a Sphinx Python documentation page into structured sections and in-scope outbound links."""
    soup = BeautifulSoup(html, "lxml")

    # Strip boilerplate elements that pollute search
    for selector in (
        "script",
        "style",
        "nav",
        "footer",
        "header",
        ".sphinxsidebar",
        ".related",
        ".mobile-nav",
        ".menu-wrapper",
        ".clearer",
        "#searchbox",
    ):
        for el in soup.select(selector):
            el.decompose()

    # Collect outbound links before slicing body
    outbound_links: list[str] = []
    seen_links: set[str] = set()
    main_root = (
        soup.select_one("div.body[role='main']")
        or soup.select_one("div[role='main']")
        or soup.select_one("article")
        or soup.select_one("main")
        or soup.body
    )
    if main_root is None:
        return [], []

    for a in main_root.find_all("a", href=True):
        href = str(a.get("href", "")).strip()
        if not href:
            continue
        norm = normalize_url(href, base_url=page_url)
        if norm and norm not in seen_links and is_allowed_doc_url(norm, version):
            seen_links.add(norm)
            outbound_links.append(norm)

    # Determine clean page title
    h1 = main_root.find("h1")
    if h1:
        page_title = _extract_heading_text(h1)
    elif soup.title and soup.title.string:
        page_title = _clean_text(soup.title.string.split("—")[0].split(" - Python ")[0])
    else:
        page_title = relative_doc_path(page_url, version)

    doc_path = relative_doc_path(page_url, version)
    category = _infer_category(doc_path)
    now_iso = datetime.now(timezone.utc).isoformat()

    sections: list[DocSection] = []
    seen_ids: set[str] = set()
    section_tags = main_root.find_all("section")

    def _heading_lineage(sec: Tag) -> list[str]:
        lineage: list[str] = []
        curr: Tag | None = sec
        while curr is not None and curr != main_root:
            if curr.name == "section":
                htag = curr.find(["h1", "h2", "h3", "h4", "h5", "h6"], recursive=False)
                if htag:
                    htxt = _extract_heading_text(htag)
                    if htxt:
                        lineage.append(htxt)
            curr = curr.parent if isinstance(curr.parent, Tag) else None
        lineage.reverse()
        return lineage or [page_title]

    for idx, sec_tag in enumerate(section_tags):
        if len(sections) >= max_sections_per_page:
            break
        htag = sec_tag.find(["h1", "h2", "h3", "h4", "h5", "h6"], recursive=False)
        heading = _extract_heading_text(htag) if htag else page_title
        anchor = str(sec_tag.get("id") or "").strip()
        if not anchor and htag and htag.get("id"):
            anchor = str(htag.get("id")).strip()

        text, code_blocks = _extract_direct_content(sec_tag)
        # Skip empty container sections and tiny stub headings
        if len(text) < 40:
            continue

        sec_url = f"{page_url}#{anchor}" if anchor else page_url
        doc_id = _make_doc_id(version, doc_path, anchor, idx)
        if doc_id in seen_ids:
            doc_id = f"{doc_id}_{idx}"
        seen_ids.add(doc_id)

        content_hash = hashlib.sha256(f"{heading}\n{text}".encode("utf-8")).hexdigest()[:16]
        words = text.split()
        sections.append(
            DocSection(
                doc_id=doc_id,
                version=version,
                url=sec_url,
                page_url=page_url,
                doc_path=doc_path,
                page_title=page_title,
                heading=heading,
                heading_path=_heading_lineage(sec_tag),
                anchor=anchor,
                text=text,
                code_blocks=code_blocks,
                category=category,
                char_count=len(text),
                word_count=len(words),
                content_hash=content_hash,
                crawled_at=now_iso,
            )
        )

    # Fallback if page did not use <section> tags
    if not sections:
        body_text = _clean_text(main_root.get_text("\n"))
        if len(body_text) >= 40:
            if len(body_text) > 6000:
                body_text = body_text[:6000].rsplit(" ", 1)[0] + " ..."
            doc_id = _make_doc_id(version, doc_path, "", 0)
            sections.append(
                DocSection(
                    doc_id=doc_id,
                    version=version,
                    url=page_url,
                    page_url=page_url,
                    doc_path=doc_path,
                    page_title=page_title,
                    heading=page_title,
                    heading_path=[page_title],
                    anchor="",
                    text=body_text,
                    code_blocks=[],
                    category=category,
                    char_count=len(body_text),
                    word_count=len(body_text.split()),
                    content_hash=hashlib.sha256(body_text.encode("utf-8")).hexdigest()[:16],
                    crawled_at=now_iso,
                )
            )

    return sections, outbound_links
