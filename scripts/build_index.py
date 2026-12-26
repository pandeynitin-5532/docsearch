#!/usr/bin/env python3
"""CLI script to build InvertedIndex (BM25), Vector Store, and Autocomplete Trie."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from docsearch.api.service import build_all_indexes
from docsearch.config import get_settings
from docsearch.logging_utils import configure_logging


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    stats = build_all_indexes(settings)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
