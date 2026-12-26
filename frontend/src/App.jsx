import React, { useCallback, useEffect, useState } from "react";
import { api } from "./api.js";
import AnswerPanel from "./components/AnswerPanel.jsx";
import CompareView from "./components/CompareView.jsx";
import DashboardView from "./components/DashboardView.jsx";
import HistoryView from "./components/HistoryView.jsx";
import {
  IconChart,
  IconDiff,
  IconHistory,
  IconMenu,
  IconMoon,
  IconSearch,
  IconSun,
} from "./components/Icons.jsx";
import ResultCard from "./components/ResultCard.jsx";
import SearchBar from "./components/SearchBar.jsx";
import ToastStack from "./components/Toast.jsx";

const STARTER_QUERIES = [
  "How do I use pattern matching in Python?",
  "asyncio TaskGroup concurrent tasks",
  "ExceptionGroup and except* syntax",
  "tomllib parse TOML file",
  "dataclasses field default_factory",
  "free-threaded CPython Python 3.13",
];

const NAV_ITEMS = [
  { id: "search", label: "Search & RAG", icon: IconSearch },
  { id: "compare", label: "Version Diff", icon: IconDiff },
  { id: "dashboard", label: "Dashboard", icon: IconChart },
  { id: "history", label: "History", icon: IconHistory },
];

export default function App() {
  const [tab, setTab] = useState("search");
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [theme, setTheme] = useState(() => {
    try {
      return localStorage.getItem("docsearch-theme") || "light";
    } catch {
      return "light";
    }
  });

  const [meta, setMeta] = useState({
    versions: ["3.11", "3.12", "3.13"],
    categories: [],
    total_docs: 0,
    vocab_size: 0,
    trie_terms: 0,
    ollama_available: false,
  });
  const [apiError, setApiError] = useState("");

  // Search state
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("hybrid");
  const [version, setVersion] = useState("all");
  const [category, setCategory] = useState("all");
  const [topK, setTopK] = useState(10);
  const [bm25Weight, setBm25Weight] = useState(1.0);
  const [vectorWeight, setVectorWeight] = useState(1.0);
  const [useLlm, setUseLlm] = useState(true);

  const [searchData, setSearchData] = useState(null);
  const [ragData, setRagData] = useState(null);
  const [loadingSearch, setLoadingSearch] = useState(false);
  const [loadingRag, setLoadingRag] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [ragError, setRagError] = useState("");

  // History state
  const [historyItems, setHistoryItems] = useState([]);
  const [loadingHistory, setLoadingHistory] = useState(false);

  // Toast notifications
  const [toasts, setToasts] = useState([]);
  const notify = useCallback((message, type = "info") => {
    const id = `${Date.now()}-${Math.random()}`;
    setToasts((prev) => [...prev.slice(-3), { id, message, type }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 3400);
  }, []);

  const dismissToast = useCallback((id) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem("docsearch-theme", theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const loadMeta = useCallback(async () => {
    try {
      const data = await api.meta();
      setMeta(data);
      setApiError("");
    } catch (err) {
      setApiError(err.message || "Backend API unreachable");
    }
  }, []);

  useEffect(() => {
    loadMeta();
  }, [loadMeta]);

  const loadHistory = useCallback(async () => {
    setLoadingHistory(true);
    try {
      const res = await api.history(50);
      setHistoryItems(res.items || []);
    } catch (err) {
      notify(`Could not load history: ${err.message}`, "error");
    } finally {
      setLoadingHistory(false);
    }
  }, [notify]);

  useEffect(() => {
    if (tab === "history") loadHistory();
  }, [tab, loadHistory]);

  const runSearch = async (overrideQuery, overrides = {}) => {
    const q = (overrideQuery ?? query).trim();
    if (!q) return;
    const activeMode = overrides.mode ?? mode;
    const activeVer = overrides.version ?? version;
    const activeCat = overrides.category ?? category;

    setTab("search");
    setMobileNavOpen(false);
    setQuery(q);
    setLoadingSearch(true);
    setLoadingRag(true);
    setSearchError("");
    setRagError("");

    const searchPromise = api
      .search({
        query: q,
        mode: activeMode,
        version: activeVer,
        category: activeCat,
        top_k: topK,
        bm25_weight: bm25Weight,
        vector_weight: vectorWeight,
      })
      .then((res) => setSearchData(res))
      .catch((err) => setSearchError(err.message))
      .finally(() => setLoadingSearch(false));

    const ragPromise = api
      .rag({
        question: q,
        version: activeVer,
        category: activeCat,
        top_k: Math.min(8, topK),
        use_llm: useLlm,
      })
      .then((res) => setRagData(res))
      .catch((err) => setRagError(err.message))
      .finally(() => setLoadingRag(false));

    await Promise.all([searchPromise, ragPromise]);
  };

  const resetToHome = () => {
    setTab("search");
    setSearchData(null);
    setRagData(null);
    setSearchError("");
    setRagError("");
    setQuery("");
    setMobileNavOpen(false);
  };

  const hasSearched = Boolean(searchData || loadingSearch || searchError);

  return (
    <div className="shell">
      {/* Desktop / Mobile Sidebar */}
      <aside className={`sidebar ${mobileNavOpen ? "open" : ""}`} aria-label="Primary navigation">
        <button type="button" className="brand" onClick={resetToHome}>
          <span className="brand-mark">D</span>
          <div className="brand-text">
            <span className="brand-name">DocSearch</span>
            <span className="brand-sub">Python RAG Engine</span>
          </div>
        </button>

        <nav className="side-nav">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                type="button"
                className={`side-nav-btn ${tab === item.id ? "active" : ""}`}
                aria-current={tab === item.id ? "page" : undefined}
                onClick={() => {
                  setTab(item.id);
                  setMobileNavOpen(false);
                }}
              >
                <Icon size={17} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div className="engine-status">
            <span className={`dot ${apiError ? "dot-err" : meta.ollama_available ? "dot-ok" : "dot-info"}`} />
            <div>
              <div className="engine-status-title">
                {apiError ? "API Offline" : meta.ollama_available ? "Ollama LLM Online" : "Extractive Mode"}
              </div>
              <div className="engine-status-sub num">
                {meta.total_docs ? `${meta.total_docs.toLocaleString()} sections indexed` : "No index loaded"}
              </div>
            </div>
          </div>

          <button
            type="button"
            className="theme-btn"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
            aria-label={`Switch to ${theme === "light" ? "dark" : "light"} mode`}
          >
            {theme === "light" ? <IconMoon /> : <IconSun />}
            <span>{theme === "light" ? "Dark mode" : "Light mode"}</span>
          </button>
        </div>
      </aside>

      {mobileNavOpen && <div className="nav-backdrop" onClick={() => setMobileNavOpen(false)} />}

      {/* Main Content Area */}
      <div className="workspace">
        <header className="mobile-bar">
          <button type="button" className="icon-btn" onClick={() => setMobileNavOpen(true)} aria-label="Open menu">
            <IconMenu />
          </button>
          <span className="brand-name">DocSearch</span>
          <button
            type="button"
            className="icon-btn"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
            aria-label="Toggle theme"
          >
            {theme === "light" ? <IconMoon /> : <IconSun />}
          </button>
        </header>

        <main className="main">
          {apiError && (
            <div className="banner-err" role="alert">
              <span><strong>Backend connection issue:</strong> {apiError}</span>
              <button type="button" className="btn btn-ghost btn-sm" onClick={loadMeta}>Retry</button>
            </div>
          )}

          {tab === "compare" && (
            <CompareView versions={meta.versions || ["3.11", "3.12", "3.13"]} onNotify={notify} />
          )}

          {tab === "dashboard" && (
            <DashboardView onNotify={notify} onIndexRebuilt={loadMeta} />
          )}

          {tab === "history" && (
            <HistoryView
              items={historyItems}
              loading={loadingHistory}
              onRefresh={loadHistory}
              onSelect={(item) => {
                setMode(item.mode);
                setVersion(item.version);
                setCategory(item.category);
                runSearch(item.query, { mode: item.mode, version: item.version, category: item.category });
              }}
              onClear={async () => {
                try {
                  await api.clearHistory();
                  setHistoryItems([]);
                  notify("Search history cleared", "success");
                } catch (err) {
                  notify(`Failed to clear history: ${err.message}`, "error");
                }
              }}
            />
          )}

          {tab === "search" && !hasSearched && (
            <section className="hero">
              <div className="hero-eyebrow">
                <span className="dot dot-ok" />
                <span>
                  {meta.total_docs
                    ? `${meta.total_docs.toLocaleString()} sections · Python ${(meta.versions || []).join(", ")}`
                    : "Version-Aware Search & RAG Engine"}
                </span>
              </div>
              <h1>Search Python documentation with verified citations.</h1>
              <p className="hero-sub">
                Custom Okapi BM25 inverted index fused with dense vector embeddings via Reciprocal Rank Fusion,
                Trie prefix autocomplete, grounded answers, and side-by-side version diffs.
              </p>

              <SearchBar
                query={query}
                setQuery={setQuery}
                mode={mode}
                setMode={setMode}
                version={version}
                setVersion={setVersion}
                category={category}
                setCategory={setCategory}
                topK={topK}
                setTopK={setTopK}
                bm25Weight={bm25Weight}
                setBm25Weight={setBm25Weight}
                vectorWeight={vectorWeight}
                setVectorWeight={setVectorWeight}
                useLlm={useLlm}
                setUseLlm={setUseLlm}
                versions={meta.versions || []}
                categories={meta.categories || []}
                onSearch={runSearch}
                loading={loadingSearch}
              />

              <div className="starter-grid">
                {STARTER_QUERIES.map((sq) => (
                  <button key={sq} type="button" className="starter-chip" onClick={() => runSearch(sq)}>
                    {sq}
                  </button>
                ))}
              </div>

              <div className="hero-metrics">
                <div className="hero-stat">
                  <strong className="num">{meta.vocab_size ? meta.vocab_size.toLocaleString() : "—"}</strong>
                  <span>Indexed Terms</span>
                </div>
                <div className="hero-stat">
                  <strong className="num">{meta.trie_terms ? meta.trie_terms.toLocaleString() : "—"}</strong>
                  <span>Trie Suggestions</span>
                </div>
                <div className="hero-stat">
                  <strong className="num">{(meta.versions || []).length}</strong>
                  <span>Python Versions</span>
                </div>
                <div className="hero-stat">
                  <strong>RRF</strong>
                  <span>Hybrid Fusion</span>
                </div>
              </div>
            </section>
          )}

          {tab === "search" && hasSearched && (
            <section className="results-layout">
              <SearchBar
                query={query}
                setQuery={setQuery}
                mode={mode}
                setMode={setMode}
                version={version}
                setVersion={setVersion}
                category={category}
                setCategory={setCategory}
                topK={topK}
                setTopK={setTopK}
                bm25Weight={bm25Weight}
                setBm25Weight={setBm25Weight}
                vectorWeight={vectorWeight}
                setVectorWeight={setVectorWeight}
                useLlm={useLlm}
                setUseLlm={setUseLlm}
                versions={meta.versions || []}
                categories={meta.categories || []}
                onSearch={runSearch}
                onClear={() => {
                  setSearchError("");
                  setRagError("");
                }}
                loading={loadingSearch}
                compact
              />

              {searchData?.version_intent?.is_comparison && (
                <div className="intent-banner">
                  <span>Detected a Python version comparison query.</span>
                  <button type="button" className="btn btn-sm btn-primary" onClick={() => setTab("compare")}>
                    Open Version Diff →
                  </button>
                </div>
              )}

              <AnswerPanel ragData={ragData} loading={loadingRag} error={ragError} onNotify={notify} />

              {searchError && <div className="panel error-box" role="alert">{searchError}</div>}

              {searchData && (
                <div className="results-meta-bar">
                  <span>
                    <strong className="num">{searchData.total}</strong> results via <strong>{searchData.mode}</strong>
                    {searchData.version !== "all" ? ` · Python ${searchData.version}` : ""}
                    {searchData.category !== "all" ? ` · ${searchData.category}` : ""}
                  </span>
                  <span className="muted num">
                    {searchData.latency_ms} ms {searchData.cached ? "· cache hit" : ""}
                  </span>
                </div>
              )}

              {loadingSearch && !searchData && (
                <div className="panel"><div className="skeleton-line wide" /><div className="skeleton-line" /></div>
              )}

              {!loadingSearch && searchData && searchData.results.length === 0 && (
                <div className="panel empty-state">
                  <h3>No matching sections found</h3>
                  <p className="muted">Try broadening your query, clearing version/category filters, or switching to Hybrid RRF.</p>
                </div>
              )}

              <div className="results-list">
                {(searchData?.results || []).map((r, i) => (
                  <ResultCard key={r.doc_id} result={r} rank={i + 1} />
                ))}
              </div>
            </section>
          )}
        </main>
      </div>

      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}
