"""robots.txt fetching, parsing, and caching."""

from __future__ import annotations

import logging
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

logger = logging.getLogger(__name__)


class RobotsCache:
    """Caches robots.txt rules per origin and safely enforces crawl permissions."""

    def __init__(self, user_agent: str, timeout: int = 10) -> None:
        self.user_agent = user_agent
        self.timeout = timeout
        self._parsers: dict[str, RobotFileParser] = {}
        self._crawl_delays: dict[str, float | None] = {}

    def _load(self, origin: str, session: requests.Session | None = None) -> RobotFileParser:
        if origin in self._parsers:
            return self._parsers[origin]

        robots_url = f"{origin}/robots.txt"
        parser = RobotFileParser()
        parser.set_url(robots_url)

        client = session or requests.Session()
        try:
            resp = client.get(
                robots_url,
                headers={"User-Agent": self.user_agent},
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                parser.parse(resp.text.splitlines())
                delay = parser.crawl_delay(self.user_agent)
                if delay is None:
                    delay = parser.crawl_delay("*")
                self._crawl_delays[origin] = float(delay) if delay is not None else None
                logger.info("Loaded robots.txt from %s (crawl_delay=%s)", robots_url, delay)
            elif resp.status_code in (401, 403):
                # Conservative: disallow all if robots.txt is forbidden
                parser.parse(["User-agent: *", "Disallow: /"])
                logger.warning("robots.txt returned %s at %s; disallowing", resp.status_code, origin)
            else:
                # 404 means no robots restrictions
                parser.allow_all = True
                logger.info("No robots.txt at %s (status=%s); allowing", robots_url, resp.status_code)
        except requests.RequestException as exc:
            logger.warning("Failed to fetch robots.txt from %s: %s; defaulting to disallow", robots_url, exc)
            parser.parse(["User-agent: *", "Disallow: /"])

        self._parsers[origin] = parser
        return parser

    def can_fetch(self, url: str, session: requests.Session | None = None) -> bool:
        """Return True only if robots.txt permits fetching the URL."""
        parsed = urlparse(url)
        if not parsed.scheme or not parsed.netloc:
            return False
        origin = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
        parser = self._load(origin, session=session)
        return parser.can_fetch(self.user_agent, url)

    def crawl_delay(self, origin: str) -> float | None:
        return self._crawl_delays.get(origin.lower())
