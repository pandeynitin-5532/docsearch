import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";
import { IconSearch, IconSliders } from "./Icons.jsx";

export default function SearchBar({
  query,
  setQuery,
  mode,
  setMode,
  version,
  setVersion,
  category,
  setCategory,
  topK,
  setTopK,
  bm25Weight,
  setBm25Weight,
  vectorWeight,
  setVectorWeight,
  useLlm,
  setUseLlm,
  versions,
  categories,
  onSearch,
  onClear,
  loading,
  compact = false,
}) {
  const [suggestions, setSuggestions] = useState([]);
  const [acMs, setAcMs] = useState(null);
  const [showDropdown, setShowDropdown] = useState(false);
  const [showTuning, setShowTuning] = useState(false);
  const [activeIdx, setActiveIdx] = useState(-1);
  const [validationError, setValidationError] = useState("");
  const wrapRef = useRef(null);

  useEffect(() => {
    const trimmed = query.trim();
    if (trimmed.length < 2) {
      setSuggestions([]);
      setAcMs(null);
      return;
    }
    const timer = setTimeout(async () => {
      const t0 = performance.now();
      try {
        const res = await api.autocomplete(trimmed, 7);
        setSuggestions(res.suggestions || []);
        setAcMs(Math.round(performance.now() - t0));
      } catch {
        setSuggestions([]);
      }
    }, 110);
    return () => clearTimeout(timer);
  }, [query]);

  useEffect(() => {
    const handleClick = (e) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target)) {
        setShowDropdown(false);
      }
    };
    document.addEventListener("mousedown", handleClick);
    return () => document.removeEventListener("mousedown", handleClick);
  }, []);

  const submitQuery = (text) => {
    const q = (text ?? query).trim();
    if (!q) {
      setValidationError("Enter a search query or Python API symbol first.");
      return;
    }
    if (q.length > 400) {
      setValidationError("Query must be 400 characters or fewer.");
      return;
    }
    setValidationError("");
    setShowDropdown(false);
    setActiveIdx(-1);
    onSearch(q);
  };

  const handleKeyDown = (e) => {
    if (!showDropdown || suggestions.length === 0) {
      if (e.key === "Enter") {
        e.preventDefault();
        submitQuery();
      }
      return;
    }
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActiveIdx((prev) => (prev + 1) % suggestions.length);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActiveIdx((prev) => (prev <= 0 ? suggestions.length - 1 : prev - 1));
    } else if (e.key === "Escape") {
      setShowDropdown(false);
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (activeIdx >= 0 && suggestions[activeIdx]) {
        const chosen = suggestions[activeIdx].term;
        setQuery(chosen);
        submitQuery(chosen);
      } else {
        submitQuery();
      }
    }
  };

  return (
    <div className={`search-shell ${compact ? "search-shell--compact" : ""}`} ref={wrapRef}>
      <form
        className={`search-bar ${validationError ? "has-error" : ""}`}
        onSubmit={(e) => {
          e.preventDefault();
          submitQuery();
        }}
        noValidate
      >
        <span className="search-icon"><IconSearch size={19} /></span>
        <input
          type="text"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            if (validationError) setValidationError("");
            setShowDropdown(true);
            setActiveIdx(-1);
          }}
          onFocus={() => setShowDropdown(true)}
          onKeyDown={handleKeyDown}
          placeholder="Search Python docs… e.g. 'pattern matching' or 'asyncio TaskGroup'"
          aria-label="Search Python documentation"
          aria-invalid={Boolean(validationError)}
          autoComplete="off"
        />
        {query && (
          <button
            type="button"
            className="icon-btn"
            onClick={() => {
              setQuery("");
              setSuggestions([]);
              setValidationError("");
              onClear?.();
            }}
            aria-label="Clear search"
          >
            ×
          </button>
        )}
        <button
          type="button"
          className={`btn btn-ghost btn-sm tune-toggle ${showTuning ? "active" : ""}`}
          onClick={() => setShowTuning((v) => !v)}
          aria-expanded={showTuning}
          title="Tune retrieval weights and options"
        >
          <IconSliders size={15} />
          <span className="hide-sm">Tune</span>
        </button>
        <button type="submit" className="btn btn-primary" disabled={loading}>
          {loading ? "Searching…" : "Search"}
        </button>
      </form>

      {validationError && <div className="field-error" role="alert">{validationError}</div>}

      {showDropdown && suggestions.length > 0 && (
        <ul className="autocomplete-list" role="listbox" aria-label="Search suggestions">
          {acMs !== null && (
            <li className="autocomplete-head">
              <span>Trie Autocomplete</span>
              <span className="mono">{acMs} ms</span>
            </li>
          )}
          {suggestions.map((item, idx) => (
            <li
              key={item.term}
              role="option"
              aria-selected={idx === activeIdx}
              className={`autocomplete-item ${idx === activeIdx ? "active" : ""}`}
              onMouseDown={(e) => {
                e.preventDefault();
                setQuery(item.term);
                submitQuery(item.term);
              }}
            >
              <span className="ac-term">{item.term}</span>
              <span className="ac-score mono">w:{item.score}</span>
            </li>
          ))}
        </ul>
      )}

      <div className="filter-row">
        <div className="segmented" role="tablist" aria-label="Retrieval mode">
          {[
            { id: "hybrid", label: "Hybrid RRF" },
            { id: "bm25", label: "BM25 Keyword" },
            { id: "vector", label: "Vector" },
          ].map((m) => (
            <button
              key={m.id}
              type="button"
              role="tab"
              aria-selected={mode === m.id}
              className={`seg-btn ${mode === m.id ? "active" : ""}`}
              onClick={() => setMode(m.id)}
            >
              {m.label}
            </button>
          ))}
        </div>

        <div className="select-group">
          <label className="select-wrap">
            <span>Version</span>
            <select value={version} onChange={(e) => setVersion(e.target.value)}>
              <option value="all">All ({versions.join(", ") || "—"})</option>
              {versions.map((v) => (
                <option key={v} value={v}>Python {v}</option>
              ))}
            </select>
          </label>

          <label className="select-wrap">
            <span>Category</span>
            <select value={category} onChange={(e) => setCategory(e.target.value)}>
              <option value="all">All Sections</option>
              {categories.map((c) => (
                <option key={c} value={c}>{c}</option>
              ))}
            </select>
          </label>
        </div>
      </div>

      {showTuning && (
        <div className="tuning-panel">
          <div className="tuning-item">
            <label htmlFor="bm25-w">
              <span>BM25 Weight</span>
              <strong className="mono">{Number(bm25Weight).toFixed(1)}</strong>
            </label>
            <input
              id="bm25-w"
              type="range"
              min="0"
              max="3"
              step="0.1"
              value={bm25Weight}
              onChange={(e) => setBm25Weight(parseFloat(e.target.value))}
            />
          </div>

          <div className="tuning-item">
            <label htmlFor="vec-w">
              <span>Vector Weight</span>
              <strong className="mono">{Number(vectorWeight).toFixed(1)}</strong>
            </label>
            <input
              id="vec-w"
              type="range"
              min="0"
              max="3"
              step="0.1"
              value={vectorWeight}
              onChange={(e) => setVectorWeight(parseFloat(e.target.value))}
            />
          </div>

          <div className="tuning-item">
            <label htmlFor="top-k">
              <span>Results (Top-K)</span>
              <strong className="mono">{topK}</strong>
            </label>
            <select id="top-k" value={topK} onChange={(e) => setTopK(Number(e.target.value))}>
              {[5, 10, 15, 20, 30].map((n) => (
                <option key={n} value={n}>{n} sections</option>
              ))}
            </select>
          </div>

          <label className="tuning-toggle">
            <input type="checkbox" checked={useLlm} onChange={(e) => setUseLlm(e.target.checked)} />
            <span>Prefer Ollama LLM (auto-fallback if offline)</span>
          </label>
        </div>
      )}
    </div>
  );
}
