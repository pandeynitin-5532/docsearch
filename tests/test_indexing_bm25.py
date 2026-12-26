from pathlib import Path

from docsearch.indexing.bm25 import BM25Retriever
from docsearch.indexing.inverted_index import InvertedIndex
from docsearch.indexing.snippets import build_snippet
from docsearch.indexing.text_processing import stem, tokenize


def test_tokenizer_splits_identifiers_and_keeps_python_keywords():
    toks = tokenize("How to use asyncio.TaskGroup with match case?")
    assert "match" in toks
    assert "case" in toks
    assert "task" in toks
    assert "group" in toks
    assert "how" not in toks


def test_stemmer_handles_common_suffixes():
    assert stem("dictionaries") == "dictionary"
    assert stem("matching") == "match"
    assert stem("classes") == "class"


def test_bm25_title_boost_and_version_filter(tmp_path: Path):
    idx = InvertedIndex()
    idx.add_document(
        {
            "doc_id": "d_body",
            "version": "3.12",
            "url": "https://docs.python.org/3.12/a.html",
            "page_url": "https://docs.python.org/3.12/a.html",
            "doc_path": "a.html",
            "page_title": "General guide",
            "heading": "Overview",
            "heading_path": ["Overview"],
            "text": "This long note briefly mentions tomllib once at the very end among unrelated words " * 5,
            "category": "general",
        }
    )
    idx.add_document(
        {
            "doc_id": "d_title",
            "version": "3.12",
            "url": "https://docs.python.org/3.12/library/tomllib.html",
            "page_url": "https://docs.python.org/3.12/library/tomllib.html",
            "doc_path": "library/tomllib.html",
            "page_title": "tomllib",
            "heading": "tomllib module",
            "heading_path": ["tomllib"],
            "text": "Parse TOML configuration files.",
            "category": "library",
        }
    )
    idx.add_document(
        {
            "doc_id": "d_other_ver",
            "version": "3.13",
            "url": "https://docs.python.org/3.13/library/tomllib.html",
            "page_url": "https://docs.python.org/3.13/library/tomllib.html",
            "doc_path": "library/tomllib.html",
            "page_title": "tomllib",
            "heading": "tomllib module",
            "heading_path": ["tomllib"],
            "text": "Parse TOML configuration files.",
            "category": "library",
        }
    )
    idx.finalize()
    idx.save(tmp_path)
    reloaded = InvertedIndex.load(tmp_path)
    bm25 = BM25Retriever(reloaded)

    hits = bm25.search("tomllib", version="3.12")
    assert [h.doc_id for h in hits] == ["d_title", "d_body"]
    assert hits[0].explanation["method"] == "bm25"


def test_snippet_focuses_around_query_terms():
    long_text = ("unrelated filler words " * 30) + "pattern matching with match case" + (" trailing text" * 20)
    snip = build_snippet(long_text, "pattern matching", max_chars=120)
    assert "pattern matching" in snip.lower()
