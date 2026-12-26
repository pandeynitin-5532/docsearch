#!/usr/bin/env python3
"""CLI script to crawl official Python documentation (Stage 1)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docsearch.config import get_settings
from docsearch.crawler import DocCrawler
from docsearch.logging_utils import configure_logging


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    parser = argparse.ArgumentParser(description="Crawl official Python documentation versions.")
    parser.add_argument(
        "--versions",
        default=",".join(settings.crawl_versions),
        help="Comma-separated Python doc versions (e.g. 3.11,3.12,3.13)",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=settings.crawl_max_pages_per_version,
        help="Maximum pages to crawl per version",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=settings.crawl_rate_limit_seconds,
        help="Seconds to wait between requests",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh instead of resuming from saved crawl state",
    )
    args = parser.parse_args()

    versions = [v.strip() for v in args.versions.split(",") if v.strip()]
    crawler = DocCrawler(
        processed_dir=settings.processed_dir,
        state_dir=settings.crawl_state_dir,
        user_agent=settings.crawl_user_agent,
        rate_limit_seconds=args.rate_limit,
        timeout_seconds=settings.crawl_timeout_seconds,
        max_retries=settings.crawl_max_retries,
    )
    try:
        results = []
        for ver in versions:
            stats = crawler.crawl_version(
                version=ver,
                max_pages=args.max_pages,
                resume=not args.no_resume,
            )
            results.append(stats.to_dict())
        print(json.dumps(results, indent=2))
    finally:
        crawler.close()


if __name__ == "__main__":
    main()
