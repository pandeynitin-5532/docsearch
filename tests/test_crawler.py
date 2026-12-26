from pathlib import Path

from docsearch.crawler.parser import parse_doc_page
from docsearch.crawler.state import CrawlState
from docsearch.crawler.url_utils import is_allowed_doc_url, normalize_url


def test_url_normalization_strips_fragments_and_tracking():
    url = normalize_url(
        "../library/pathlib.html?highlight=path&utm_source=x#pathlib.Path",
        base_url="https://docs.python.org/3.12/tutorial/index.html",
    )
    assert url == "https://docs.python.org/3.12/library/pathlib.html"


def test_url_allowlist_enforces_host_and_version():
    assert is_allowed_doc_url("https://docs.python.org/3.12/library/json.html", "3.12")
    assert not is_allowed_doc_url("https://docs.python.org/3.11/library/json.html", "3.12")
    assert not is_allowed_doc_url("https://evil.example.com/3.12/library/json.html", "3.12")
    assert not is_allowed_doc_url("https://docs.python.org/3.12/_static/basic.css", "3.12")
    assert not is_allowed_doc_url("https://docs.python.org/3.12/genindex.html", "3.12")
    assert normalize_url("javascript:alert(1)") is None


def test_parse_doc_page_extracts_sections_code_and_links():
    html = """
    <html><head><title>tomllib — Python 3.12</title></head>
    <body>
      <nav><a href="https://evil.com">ignore</a></nav>
      <div class="body" role="main">
        <section id="module-tomllib">
          <h1>tomllib — Parse TOML files<a class="headerlink" href="#module-tomllib">¶</a></h1>
          <p>This module provides an interface for parsing TOML 1.0.0 files cleanly in Python standard library.</p>
          <div class="highlight-python3"><pre>import tomllib\ntomllib.loads("a = 1")</pre></div>
          <a href="json.html">json module</a>
          <a href="https://other.org/page.html">external</a>
        </section>
      </div>
    </body></html>
    """
    sections, links = parse_doc_page(html, "https://docs.python.org/3.12/library/tomllib.html", "3.12")
    assert len(sections) == 1
    sec = sections[0]
    assert sec.version == "3.12"
    assert sec.heading == "tomllib — Parse TOML files"
    assert "TOML 1.0.0" in sec.text
    assert len(sec.code_blocks) == 1
    assert links == ["https://docs.python.org/3.12/library/json.html"]


def test_crawl_state_persists_and_resumes(tmp_path: Path):
    state_file = tmp_path / "state.json"
    st = CrawlState(state_file)
    assert st.enqueue("https://docs.python.org/3.12/a.html")
    assert not st.enqueue("https://docs.python.org/3.12/a.html")
    st.mark_visited("https://docs.python.org/3.12/done.html")
    st.save()

    loaded = CrawlState(state_file)
    assert loaded.load()
    assert "https://docs.python.org/3.12/done.html" in loaded.visited
    assert loaded.pop() == "https://docs.python.org/3.12/a.html"
