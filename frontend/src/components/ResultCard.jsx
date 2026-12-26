import React, { useState } from "react";
import { IconExternal } from "./Icons.jsx";
import ScoreBreakdown from "./ScoreBreakdown.jsx";

const PY_KEYWORDS = new Set([
  "def", "class", "return", "import", "from", "as", "if", "elif", "else",
  "for", "while", "try", "except", "finally", "with", "async", "await",
  "match", "case", "yield", "lambda", "pass", "break", "continue", "raise",
  "True", "False", "None", "and", "or", "not", "in", "is",
]);

function highlightText(text, terms) {
  const safeTerms = (terms || []).filter((t) => t && t.length >= 2).slice(0, 8);
  if (safeTerms.length === 0) return text;
  const escaped = safeTerms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const regex = new RegExp(`(${escaped.join("|")})`, "gi");
  const parts = String(text || "").split(regex);
  const lowerSet = new Set(safeTerms.map((t) => t.toLowerCase()));
  return parts.map((part, i) =>
    lowerSet.has(part.toLowerCase()) ? <mark key={i} className="hl">{part}</mark> : part
  );
}

function CodeBlock({ code }) {
  return (
    <pre className="code-block">
      <code>
        {String(code).split("\n").map((line, i) => {
          const trimmed = line.trim();
          if (trimmed.startsWith("#")) {
            return <div key={i} className="tok-comment">{line}</div>;
          }
          const tokens = line.split(/(\s+|[()[\]{}:,=.]+)/g);
          return (
            <div key={i}>
              {tokens.map((tok, j) => {
                if (PY_KEYWORDS.has(tok)) return <span key={j} className="tok-kw">{tok}</span>;
                if (/^["'].*["']$/.test(tok)) return <span key={j} className="tok-str">{tok}</span>;
                return tok;
              })}
            </div>
          );
        })}
      </code>
    </pre>
  );
}

export default function ResultCard({ result, rank }) {
  const [expanded, setExpanded] = useState(false);
  const exp = result.explanation || {};

  return (
    <article className="panel result-card">
      <div className="result-head">
        <div className="result-meta">
          <span className="rank-num">#{rank}</span>
          <span className="ver-chip">Python {result.version}</span>
          <span className="cat-chip">{result.category}</span>
          {Array.isArray(exp.channels) && exp.channels.map((ch) => (
            <span key={ch} className="chan-chip">{ch}</span>
          ))}
        </div>
        <span className="score-pill num" title="Ranking score">
          {exp.method === "hybrid_rrf" ? "RRF" : exp.method === "vector" ? "cos" : "BM25"} {Number(result.score).toFixed(4)}
        </span>
      </div>

      <h3 className="result-title">
        <a href={result.url} target="_blank" rel="noopener noreferrer">
          {highlightText(result.heading, result.highlight_terms)}
        </a>
      </h3>
      <div className="result-breadcrumb">
        {result.page_title} <span className="sep">/</span> <span className="mono">{result.doc_path}</span>
      </div>

      <p className="result-snippet">
        {highlightText(result.snippet, result.highlight_terms)}
      </p>

      <div className="result-actions">
        <button
          type="button"
          className="btn btn-ghost btn-sm"
          onClick={() => setExpanded((v) => !v)}
          aria-expanded={expanded}
        >
          {expanded ? "Hide details" : "Inspect section & score"}
        </button>
        <a className="btn btn-ghost btn-sm" href={result.url} target="_blank" rel="noopener noreferrer">
          Official docs <IconExternal />
        </a>
      </div>

      {expanded && (
        <div className="result-expanded">
          <div className="expanded-text">{result.text}</div>
          {result.code_blocks && result.code_blocks.length > 0 && (
            <div className="code-list">
              {result.code_blocks.slice(0, 2).map((code, i) => (
                <CodeBlock key={i} code={code} />
              ))}
            </div>
          )}
          <ScoreBreakdown explanation={exp} />
        </div>
      )}
    </article>
  );
}
