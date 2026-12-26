import React, { useState } from "react";
import { api } from "../api.js";
import { IconCopy, IconExternal } from "./Icons.jsx";

export default function CompareView({ versions, initialQuery = "", onNotify }) {
  const [query, setQuery] = useState(initialQuery || "asyncio TaskGroup");
  const [verA, setVerA] = useState(versions[0] || "3.11");
  const [verB, setVerB] = useState(versions[versions.length - 1] || "3.13");
  const [result, setResult] = useState(null);
  const [avail, setAvail] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const runCompare = async (e) => {
    e?.preventDefault();
    const q = query.trim();
    if (!q) {
      setError("Enter a Python feature or module name to compare.");
      return;
    }
    if (verA === verB) {
      setError("Select two different Python versions to compare.");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const [comp, availability] = await Promise.all([
        api.compare({ query: q, version_a: verA, version_b: verB }),
        api.availability(q),
      ]);
      setResult(comp);
      setAvail(availability);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const copyDiff = async () => {
    if (!result?.unified_diff?.length) return;
    try {
      await navigator.clipboard.writeText(result.unified_diff.join("\n"));
      onNotify?.("Unified diff copied to clipboard", "success");
    } catch {
      onNotify?.("Could not copy diff", "error");
    }
  };

  const wordDelta =
    result?.side_a?.found && result?.side_b?.found
      ? result.side_b.word_count - result.side_a.word_count
      : null;

  return (
    <div className="page-stack">
      <div className="page-header">
        <div>
          <h2>Version Comparison &amp; Diff</h2>
          <p className="muted">
            Align matching sections across two Python releases, inspect line-level diffs, and verify feature availability.
          </p>
        </div>
      </div>

      <section className="panel">
        <form className="compare-form" onSubmit={runCompare} noValidate>
          <input
            type="text"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              if (error) setError("");
            }}
            placeholder="e.g. tomllib, TaskGroup, f-string, match statement, dict"
            aria-label="Feature or API to compare"
          />
          <select value={verA} onChange={(e) => setVerA(e.target.value)} aria-label="First Python version">
            {versions.map((v) => <option key={v} value={v}>Python {v}</option>)}
          </select>
          <span className="vs-label">vs</span>
          <select value={verB} onChange={(e) => setVerB(e.target.value)} aria-label="Second Python version">
            {versions.map((v) => <option key={v} value={v}>Python {v}</option>)}
          </select>
          <button type="submit" className="btn btn-primary" disabled={loading}>
            {loading ? "Comparing…" : "Compare"}
          </button>
        </form>

        <div className="quick-chips">
          {["asyncio TaskGroup", "f-string", "match statement", "tomllib", "ExceptionGroup", "JIT compiler"].map((sample) => (
            <button key={sample} type="button" className="chip-btn" onClick={() => setQuery(sample)}>
              {sample}
            </button>
          ))}
        </div>

        {error && <div className="error-box" style={{ marginTop: 12 }} role="alert">{error}</div>}
      </section>

      {avail && (
        <section className="panel">
          <h3 className="subsection-heading">Feature Availability Matrix — “{avail.feature}”</h3>
          <div className="avail-grid">
            {avail.versions.map((v) => (
              <div key={v.version} className={`avail-card ${v.documented ? "ok" : "missing"}`}>
                <div className="avail-top">
                  <span className="avail-ver">Python {v.version}</span>
                  <span className={`badge ${v.documented ? "badge-green" : "badge-warn"}`}>
                    {v.confidence}
                  </span>
                </div>
                <div className="avail-status">
                  {v.documented ? "Documented" : "Not clearly found"}
                </div>
                {v.url && (
                  <a href={v.url} target="_blank" rel="noopener noreferrer" className="avail-link">
                    {v.heading || v.doc_path} <IconExternal size={11} />
                  </a>
                )}
              </div>
            ))}
          </div>
        </section>
      )}

      {result && (
        <>
          <section className="panel">
            <div className="panel-header">
              <div className="header-left">
                <span className={`badge ${result.status === "modified" ? "badge-accent" : result.status === "unchanged" ? "badge-green" : "badge-warn"}`}>
                  {result.status.replace("_", " ")}
                </span>
                <strong className="num">{(result.similarity_ratio * 100).toFixed(1)}% similarity</strong>
                {wordDelta !== null && (
                  <span className="muted num">
                    {wordDelta === 0 ? "0 words diff" : `${wordDelta > 0 ? "+" : ""}${wordDelta} words`}
                  </span>
                )}
              </div>
            </div>
            <p className="compare-summary">{result.summary}</p>

            <div className="side-by-side">
              {[result.side_a, result.side_b].map((side) => (
                <div key={side.version} className="side-pane">
                  <div className="side-head">
                    <span className="ver-chip">Python {side.version}</span>
                    {side.url && (
                      <a href={side.url} target="_blank" rel="noopener noreferrer" className="side-link">
                        Open <IconExternal size={12} />
                      </a>
                    )}
                  </div>
                  {side.found ? (
                    <>
                      <h4>{side.heading}</h4>
                      <div className="muted mono">{side.doc_path} · {side.word_count} words</div>
                      <pre className="side-text">{side.text}</pre>
                    </>
                  ) : (
                    <div className="empty-inline">No matching section found in Python {side.version}.</div>
                  )}
                </div>
              ))}
            </div>
          </section>

          {result.unified_diff && result.unified_diff.length > 0 && (
            <section className="panel">
              <div className="panel-header">
                <h3 className="subsection-heading" style={{ margin: 0 }}>Unified Documentation Diff</h3>
                <button type="button" className="btn btn-ghost btn-sm" onClick={copyDiff}>
                  <IconCopy /> Copy diff
                </button>
              </div>
              <pre className="diff-view">
                {result.unified_diff.map((line, i) => {
                  const cls = line.startsWith("+") && !line.startsWith("+++")
                    ? "diff-add"
                    : line.startsWith("-") && !line.startsWith("---")
                      ? "diff-del"
                      : line.startsWith("@@")
                        ? "diff-hunk"
                        : "";
                  return (
                    <div key={i} className={`diff-line ${cls}`}>
                      <span className="diff-ln num">{i + 1}</span>
                      <span>{line}</span>
                    </div>
                  );
                })}
              </pre>
            </section>
          )}
        </>
      )}
    </div>
  );
}
