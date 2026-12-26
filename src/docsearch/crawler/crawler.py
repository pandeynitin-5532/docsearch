"""Multi-version Breadth-First Search (BFS) documentation crawler."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from docsearch.crawler.fetcher import PoliteFetcher
from docsearch.crawler.parser import DocSection, parse_doc_page
from docsearch.crawler.robots import RobotsCache
from docsearch.crawler.state import CrawlState
from docsearch.crawler.url_utils import is_allowed_doc_url, normalize_url

logger = logging.getLogger(__name__)

# Curated high-value seed pages so every Python version captures core language, stdlib & whatsnew docs.
DEFAULT_SEED_PATHS = [
    "whatsnew/{version}.html",
    "whatsnew/3.11.html",
    "tutorial/controlflow.html",
    "tutorial/datastructures.html",
    "tutorial/errors.html",
    "tutorial/classes.html",
    "tutorial/modules.html",
    "tutorial/stdlib.html",
    "reference/compound_stmts.html",
    "reference/expressions.html",
    "reference/datamodel.html",
    "reference/lexical_analysis.html",
    "library/functions.html",
    "library/stdtypes.html",
    "library/exceptions.html",
    "library/typing.html",
    "library/asyncio-task.html",
    "library/asyncio.html",
    "library/pathlib.html",
    "library/json.html",
    "library/re.html",
    "library/collections.html",
    "library/itertools.html",
    "library/functools.html",
    "library/dataclasses.html",
    "library/datetime.html",
    "library/os.html",
    "library/sys.html",
    "library/subprocess.html",
    "library/urllib.parse.html",
    "library/sqlite3.html",
    "library/unittest.html",
    "library/logging.html",
    "library/argparse.html",
    "library/tomllib.html",
    "library/enum.html",
    "library/contextlib.html",
    "library/concurrent.futures.html",
    "library/threading.html",
    "library/multiprocessing.html",
    "library/csv.html",
    "library/hashlib.html",
    "library/secrets.html",
    "library/shutil.html",
    "library/glob.html",
    "library/math.html",
    "library/random.html",
    "library/statistics.html",
    "library/string.html",
    "library/copy.html",
    "library/inspect.html",
    "library/abc.html",
    "library/heapq.html",
    "library/bisect.html",
    "library/decimal.html",
    "library/zoneinfo.html",
    "library/warnings.html",
    "library/io.html",
    "library/tempfile.html",
]


@dataclass
class CrawlStats:
    version: str
    pages_fetched: int = 0
    pages_skipped_robots: int = 0
    pages_failed: int = 0
    sections_extracted: int = 0
    resumed: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def default_seed_urls(version: str) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for rel in DEFAULT_SEED_PATHS:
        formatted = rel.format(version=version)
        url = normalize_url(f"https://docs.python.org/{version}/{formatted}")
        if url and url not in seen and is_allowed_doc_url(url, version):
            seen.add(url)
            urls.append(url)
    return urls


class DocCrawler:
    """BFS crawler that collects official Python documentation per version with resume support."""

    def __init__(
        self,
        processed_dir: Path,
        state_dir: Path,
        user_agent: str,
        rate_limit_seconds: float = 0.15,
        timeout_seconds: int = 15,
        max_retries: int = 3,
        max_sections_per_page: int = 80,
        save_interval: int = 10,
    ) -> None:
        self.processed_dir = processed_dir
        self.state_dir = state_dir
        self.max_sections_per_page = max_sections_per_page
        self.save_interval = save_interval
        self.robots = RobotsCache(user_agent=user_agent, timeout=timeout_seconds)
        self.fetcher = PoliteFetcher(
            user_agent=user_agent,
            rate_limit_seconds=rate_limit_seconds,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )

    def crawl_version(
        self,
        version: str,
        max_pages: int = 60,
        resume: bool = True,
        seed_urls: list[str] | None = None,
    ) -> CrawlStats:
        """Crawl up to max_pages for a single Python documentation version."""
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)

        out_path = self.processed_dir / f"docs_{version}.jsonl"
        state_path = self.state_dir / f"state_{version}.json"
        state = CrawlState(state_path)
        stats = CrawlStats(version=version)

        loaded = resume and state.load()
        if loaded:
            stats.resumed = True
            logger.info(
                "Resuming crawl for Python %s (visited=%d, queued=%d, sections=%d)",
                version,
                len(state.visited),
                len(state.queue),
                state.sections_count,
            )
        else:
            # Fresh crawl: truncate output file cleanly
            out_path.write_text("", encoding="utf-8")
            for seed in seed_urls or default_seed_urls(version):
                norm = normalize_url(seed)
                if norm and is_allowed_doc_url(norm, version):
                    state.enqueue(norm)

        # Ensure seed check passes robots.txt crawl delay respect
        origin = "https://docs.python.org"
        robots_probe = f"{origin}/{version}/"
        if not self.robots.can_fetch(robots_probe, session=self.fetcher.session):
            logger.error("robots.txt disallows crawling %s; aborting version %s", robots_probe, version)
            stats.pages_skipped_robots += 1
            return stats

        robots_delay = self.robots.crawl_delay(origin)
        if robots_delay is not None and robots_delay > self.fetcher.rate_limit_seconds:
            logger.info("Raising rate limit to robots.txt Crawl-delay=%.2fs", robots_delay)
            self.fetcher.rate_limit_seconds = robots_delay

        seen_content_hashes: set[str] = set()
        if loaded and out_path.exists():
            with out_path.open("r", encoding="utf-8") as existing:
                for line in existing:
                    if line.strip():
                        try:
                            row = json.loads(line)
                            h = row.get("content_hash")
                            if h:
                                seen_content_hashes.add(h)
                        except json.JSONDecodeError:
                            continue

        try:
            with out_path.open("a", encoding="utf-8") as out_file:
                while stats.pages_fetched < max_pages:
                    url = state.pop()
                    if url is None:
                        break
                    if url in state.visited:
                        continue
                    if not is_allowed_doc_url(url, version):
                        state.mark_visited(url)
                        continue
                    if not self.robots.can_fetch(url, session=self.fetcher.session):
                        logger.info("Skipped by robots.txt: %s", url)
                        stats.pages_skipped_robots += 1
                        state.mark_visited(url)
                        continue

                    result = self.fetcher.fetch(url)
                    if not result.ok:
                        logger.warning("Failed %s: %s", url, result.error)
                        state.mark_failed(url, result.error or "fetch failed")
                        stats.pages_failed += 1
                        continue

                    state.mark_visited(url)
                    state.mark_visited(result.final_url)
                    stats.pages_fetched += 1

                    sections, outbound_links = parse_doc_page(
                        result.html,
                        page_url=result.final_url,
                        version=version,
                        max_sections_per_page=self.max_sections_per_page,
                    )

                    written = 0
                    for sec in sections:
                        if sec.content_hash in seen_content_hashes:
                            continue
                        seen_content_hashes.add(sec.content_hash)
                        out_file.write(json.dumps(sec.to_dict(), ensure_ascii=False) + "\n")
                        written += 1

                    stats.sections_extracted += written
                    state.sections_count += written

                    for link in outbound_links:
                        state.enqueue(link)

                    if stats.pages_fetched % self.save_interval == 0:
                        out_file.flush()
                        state.save()
                        logger.info(
                            "[%s] pages=%d/%d sections=%d queue=%d",
                            version,
                            stats.pages_fetched,
                            max_pages,
                            stats.sections_extracted,
                            len(state.queue),
                        )
        finally:
            state.save()

        logger.info(
            "Finished Python %s: pages=%d, sections=%d, failed=%d, robots_skipped=%d",
            version,
            stats.pages_fetched,
            stats.sections_extracted,
            stats.pages_failed,
            stats.pages_skipped_robots,
        )
        return stats

    def close(self) -> None:
        self.fetcher.close()
