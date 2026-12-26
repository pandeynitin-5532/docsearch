"""Rate-limited HTTP fetcher with retry logic, exponential backoff, and safe redirects."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import requests

from docsearch.crawler.url_utils import DEFAULT_HOST, normalize_url

logger = logging.getLogger(__name__)


@dataclass
class FetchResult:
    url: str
    final_url: str
    status_code: int
    content_type: str
    html: str
    ok: bool
    error: str | None = None


class PoliteFetcher:
    """Fetches HTML pages politely with per-domain rate limiting and retries."""

    def __init__(
        self,
        user_agent: str,
        rate_limit_seconds: float = 0.15,
        timeout_seconds: int = 15,
        max_retries: int = 3,
        max_redirects: int = 5,
        allowed_host: str = DEFAULT_HOST,
        max_response_bytes: int = 5 * 1024 * 1024,
    ) -> None:
        self.user_agent = user_agent
        self.rate_limit_seconds = max(0.0, rate_limit_seconds)
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.max_redirects = max_redirects
        self.allowed_host = allowed_host.lower()
        self.max_response_bytes = max_response_bytes
        self._last_request_by_host: dict[str, float] = {}

        self.session = requests.Session()
        self.session.max_redirects = max_redirects
        self.session.headers.update(
            {
                "User-Agent": self.user_agent,
                "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.1",
                "Accept-Language": "en-US,en;q=0.8",
            }
        )

    def _wait_for_rate_limit(self, host: str) -> None:
        if self.rate_limit_seconds <= 0:
            return
        last = self._last_request_by_host.get(host)
        if last is not None:
            elapsed = time.monotonic() - last
            wait_for = self.rate_limit_seconds - elapsed
            if wait_for > 0:
                time.sleep(wait_for)
        self._last_request_by_host[host] = time.monotonic()

    def fetch(self, url: str) -> FetchResult:
        """Fetch URL with retries, safe host-restricted redirects, and byte limit."""
        host = urlparse(url).netloc.lower()
        if host != self.allowed_host:
            return FetchResult(
                url=url,
                final_url=url,
                status_code=0,
                content_type="",
                html="",
                ok=False,
                error=f"disallowed host: {host}",
            )

        last_error: str | None = None
        for attempt in range(self.max_retries + 1):
            self._wait_for_rate_limit(host)
            try:
                resp = self.session.get(
                    url,
                    timeout=self.timeout_seconds,
                    allow_redirects=True,
                    stream=True,
                )
                try:
                    final_url = normalize_url(resp.url) or resp.url
                    final_host = urlparse(final_url).netloc.lower()
                    if final_host != self.allowed_host:
                        return FetchResult(
                            url=url,
                            final_url=final_url,
                            status_code=resp.status_code,
                            content_type="",
                            html="",
                            ok=False,
                            error=f"redirected outside allowed host: {final_host}",
                        )

                    status = resp.status_code
                    content_type = resp.headers.get("Content-Type", "").lower()

                    if status in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                        retry_after = resp.headers.get("Retry-After")
                        delay = (
                            float(retry_after)
                            if retry_after and retry_after.isdigit()
                            else min(10.0, 0.5 * (2**attempt))
                        )
                        logger.warning("Transient HTTP %s for %s; retrying in %.1fs", status, url, delay)
                        time.sleep(delay)
                        continue

                    if status != 200:
                        return FetchResult(
                            url=url,
                            final_url=final_url,
                            status_code=status,
                            content_type=content_type,
                            html="",
                            ok=False,
                            error=f"HTTP {status}",
                        )

                    if "text/html" not in content_type and "application/xhtml" not in content_type:
                        return FetchResult(
                            url=url,
                            final_url=final_url,
                            status_code=status,
                            content_type=content_type,
                            html="",
                            ok=False,
                            error=f"unsupported content-type: {content_type}",
                        )

                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_content(chunk_size=32768):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > self.max_response_bytes:
                            return FetchResult(
                                url=url,
                                final_url=final_url,
                                status_code=status,
                                content_type=content_type,
                                html="",
                                ok=False,
                                error=f"response exceeded {self.max_response_bytes} bytes",
                            )
                        chunks.append(chunk)

                    if "charset=" in content_type:
                        encoding = resp.encoding or "utf-8"
                        html = b"".join(chunks).decode(encoding, errors="replace")
                    else:
                        raw_bytes = b"".join(chunks)
                        try:
                            html = raw_bytes.decode("utf-8")
                        except UnicodeDecodeError:
                            encoding = resp.apparent_encoding or "utf-8"
                            html = raw_bytes.decode(encoding, errors="replace")
                    return FetchResult(
                        url=url,
                        final_url=final_url,
                        status_code=status,
                        content_type=content_type,
                        html=html,
                        ok=True,
                    )
                finally:
                    resp.close()
            except (requests.RequestException, UnicodeDecodeError) as exc:
                last_error = str(exc)
                if attempt < self.max_retries:
                    delay = min(10.0, 0.5 * (2**attempt))
                    logger.warning("Error fetching %s (%s); retrying in %.1fs", url, exc, delay)
                    time.sleep(delay)
                    continue

        return FetchResult(
            url=url,
            final_url=url,
            status_code=0,
            content_type="",
            html="",
            ok=False,
            error=last_error or "unknown fetch error",
        )

    def close(self) -> None:
        self.session.close()
