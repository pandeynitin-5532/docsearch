import React from "react";
import { IconCopy, IconExternal, IconSpark } from "./Icons.jsx";

function renderInlineCitations(text, citations) {
  const map = new Map((citations || []).map((c) => [c.citation_id, c]));
  const parts = String(text || "").split(/(\[S\d+\])/g);
  return parts.map((part, i) => {
    const match = part.match(/^\[(S\d+)\]$/);
    if (!match) return <React.Fragment key={i}>{part}</React.Fragment>;
    const cid = match[1];
    const src = map.get(cid);
    if (!src) return <span key={i} className="cite-pill cite-invalid">{part}</span>;
    return (
      <a
        key={i}
        href={src.url}
        target="_blank"
        rel="noopener noreferrer"
        className="cite-pill"
        title={`Python ${src.version} — ${src.heading}`}
      >
        {cid}
      </a>
    );
  });
}

function renderBoldAndCitations(line, citations) {
  const segments = line.split(/(\*\*[^*]+\*\*)/g);
  return segments.map((seg, idx) => {
    if (seg.startsWith("**") && seg.endsWith("**")) {
      return <strong key={idx}>{seg.slice(2, -2)}</strong>;
    }
    return <React.Fragment key={idx}>{renderInlineCitations(seg, citations)}</React.Fragment>;
  });
}

export default function AnswerPanel({ ragData, loading, error, onNotify }) {
  if (loading) {
    return (
      <section className="panel answer-panel" aria-busy="true">
        <div className="panel-header">
          <span className="badge badge-accent"><IconSpark size={13} /> Synthesizing Answer</span>
          <span className="muted">Retrieving sections &amp; verifying citations…</span>
        </div>
        <div className="skeleton-line wide" />
        <div className="skeleton-line" />
        <div className="skeleton-line short" />
      </section>
    );
  }

  if (error) {
    return (
      <section className="panel answer-panel error-box" role="alert">
        <strong>Answer generation failed:</strong> {error}
      </section>
    );
  }

  if (!ragData) return null;

  const modeLabel =
    ragData.mode === "ollama_llm"
      ? `Ollama LLM (${ragData.model})`
      : ragData.mode === "extractive_fallback"
        ? "Grounded Extractive"
        : "Insufficient Context";

  const copyAnswer = async () => {
    try {
      await navigator.clipboard.writeText(ragData.answer || "");
      onNotify?.("Answer copied to clipboard", "success");
    } catch {
      onNotify?.("Could not access clipboard", "error");
    }
  };

  const lines = String(ragData.answer || "").split("\n");

  return (
    <section className="panel answer-panel">
      <div className="panel-header">
        <div className="header-left">
          <span className={`badge ${ragData.mode === "ollama_llm" ? "badge-green" : ragData.mode === "insufficient_context" ? "badge-warn" : "badge-accent"}`}>
            <IconSpark size={12} /> {modeLabel}
          </span>
          <span className="muted num">{ragData.latency_ms} ms · {ragData.retrieved_count} retrieved</span>
          {ragData.invalid_citation_markers?.length === 0 && ragData.citations?.length > 0 && (
            <span className="badge badge-green">Citations Verified</span>
          )}
        </div>
        <button type="button" className="btn btn-ghost btn-sm" onClick={copyAnswer}>
          <IconCopy /> Copy answer
        </button>
      </div>

      {ragData.warning && <div className="warning-banner">{ragData.warning}</div>}

      <div className="answer-body">
        {lines.map((line, i) => {
          const trimmed = line.trim();
          if (!trimmed) return null;
          if (trimmed.startsWith("- ")) {
            return (
              <p key={i} className="answer-bullet">
                <span className="bullet-dot" aria-hidden="true" />
                <span>{renderBoldAndCitations(trimmed.slice(2), ragData.citations)}</span>
              </p>
            );
          }
          return <p key={i}>{renderBoldAndCitations(trimmed, ragData.citations)}</p>;
        })}
      </div>

      {ragData.citations && ragData.citations.length > 0 && (
        <div className="citations-strip">
          <div className="citations-title">Verified Documentation Sources ({ragData.citations.length})</div>
          <div className="citations-grid">
            {ragData.citations.map((c) => (
              <a
                key={c.citation_id}
                href={c.url}
                target="_blank"
                rel="noopener noreferrer"
                className={`citation-card ${c.cited_in_answer ? "cited" : ""}`}
              >
                <div className="citation-top">
                  <span className="cite-id">{c.citation_id}</span>
                  <span className="ver-chip">py{c.version}</span>
                </div>
                <div className="citation-heading">{c.heading}</div>
                <div className="citation-foot">
                  <span className="mono">{c.doc_path}</span>
                  <IconExternal size={12} />
                </div>
              </a>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
