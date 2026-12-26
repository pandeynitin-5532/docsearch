"""Web crawler package for collecting official Python documentation."""

from docsearch.crawler.crawler import CrawlStats, DocCrawler
from docsearch.crawler.parser import DocSection, parse_doc_page

__all__ = ["CrawlStats", "DocCrawler", "DocSection", "parse_doc_page"]
