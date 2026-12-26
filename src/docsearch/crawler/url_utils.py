"""URL normalization, validation, and scope-enforcement utilities."""

from __future__ import annotations

import posixpath
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

SKIP_EXTENSIONS = (
    ".pdf",
    ".zip",
    ".tar",
    ".gz",
    ".bz2",
    ".xz",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".ico",
    ".css",
    ".js",
    ".json",
    ".xml",
    ".txt",
    ".inv",
    ".woff",
    ".woff2",
    ".ttf",
    ".epub",
)

SKIP_PATH_SUBSTRINGS = (
    "/_static/",
    "/_sources/",
    "/_downloads/",
    "/genindex",
    "/py-modindex",
    "/search.html",
    "/download.html",
    "/bugs.html",
    "/license.html",
    "/copyright.html",
    "/about.html",
    "/contents.html",
)

ALLOWED_SCHEMES = {"http", "https"}
DEFAULT_HOST = "docs.python.org"


def normalize_url(raw_url: str, base_url: str | None = None) -> str | None:
    """Resolve relative links, strip fragments/tracking params, and canonicalize path."""
    if not raw_url:
        return None
    cleaned = raw_url.strip()
    if cleaned.startswith(("#", "mailto:", "javascript:", "tel:", "data:")):
        return None

    joined = urljoin(base_url, cleaned) if base_url else cleaned
    parsed = urlparse(joined)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        return None
    if not parsed.netloc:
        return None

    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    if (scheme == "https" and netloc.endswith(":443")) or (
        scheme == "http" and netloc.endswith(":80")
    ):
        netloc = netloc.rsplit(":", 1)[0]

    path = parsed.path or "/"
    norm_path = posixpath.normpath(path)
    if not norm_path.startswith("/"):
        norm_path = "/" + norm_path
    if path.endswith("/") and not norm_path.endswith("/"):
        norm_path += "/"

    # Drop Sphinx/tracking query params; keep only meaningful sorted params if any
    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in {"highlight", "utm_source", "utm_medium", "utm_campaign"}
    ]
    query = urlencode(sorted(filtered_query))

    return urlunparse((scheme, netloc, norm_path, "", query, ""))


def is_allowed_doc_url(url: str, version: str, allowed_host: str = DEFAULT_HOST) -> bool:
    """Ensure URL stays strictly inside the permitted documentation host and version prefix."""
    parsed = urlparse(url)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES:
        return False
    if parsed.netloc.lower() != allowed_host.lower():
        return False

    prefix = f"/{version}/"
    path = parsed.path
    if not path.startswith(prefix):
        return False

    lower_path = path.lower()
    if any(part in lower_path for part in SKIP_PATH_SUBSTRINGS):
        return False
    if any(lower_path.endswith(ext) for ext in SKIP_EXTENSIONS):
        return False
    if lower_path.endswith("/") or lower_path.endswith(".html"):
        return True
    return False


def relative_doc_path(url: str, version: str) -> str:
    """Return path relative to /{version}/ (e.g. library/pathlib.html)."""
    parsed = urlparse(url)
    prefix = f"/{version}/"
    if parsed.path.startswith(prefix):
        return parsed.path[len(prefix) :]
    return parsed.path.lstrip("/")
