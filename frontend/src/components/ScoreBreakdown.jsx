import React from "react";

export default function ScoreBreakdown({ explanation }) {
  if (!explanation || typeof explanation !== "object") return null;
  const method = explanation.method;
  const matched = explanation.matched_terms || {};
  const terms = Object.entries(matched);

  return (
    <div className="score-card">
      <div className="score-card-head">
        <span>Ranking Signal Breakdown</span>
        <span className="mono muted">
          {method === "hybrid_rrf"
            ? `RRF (k=${explanation.rrf_k ?? 60})`
            : method === "vector"
              ? `Cosine (${explanation.dimensions ?? 256}d)`
              : `BM25 (k1=${explanation.params?.k1 ?? 1.5}, b=${explanation.params?.b ?? 0.75})`}
        </span>
      </div>

      {method === "hybrid_rrf" && (
        <div className="rrf-grid">
          <div className="rrf-cell">
            <span className="muted">BM25 Rank</span>
            <strong>{explanation.bm25_rank ? `#${explanation.bm25_rank}` : "—"}</strong>
            <span className="mono subtle">+{Number(explanation.bm25_rrf_contrib || 0).toFixed(5)}</span>
          </div>
          <div className="rrf-cell">
            <span className="muted">Vector Rank</span>
            <strong>{explanation.vector_rank ? `#${explanation.vector_rank}` : "—"}</strong>
            <span className="mono subtle">+{Number(explanation.vector_rrf_contrib || 0).toFixed(5)}</span>
          </div>
          <div className="rrf-cell">
            <span className="muted">Fused RRF</span>
            <strong>{Number(explanation.rrf_score || 0).toFixed(5)}</strong>
            <span className="subtle">{(explanation.channels || []).join(" + ")}</span>
          </div>
        </div>
      )}

      {method === "vector" && (
        <div className="mini-bar-row">
          <span className="mono">cosine_similarity</span>
          <div className="mini-bar-track">
            <div className="mini-bar-fill fill-teal" style={{ width: `${Math.max(4, Math.min(100, (explanation.cosine_similarity || 0) * 100))}%` }} />
          </div>
          <span className="mono">{Number(explanation.cosine_similarity || 0).toFixed(4)}</span>
        </div>
      )}

      {terms.length > 0 && (
        <div className="term-table-wrap">
          <table className="term-table">
            <thead>
              <tr>
                <th>Term</th>
                <th>IDF</th>
                <th>Title</th>
                <th>Heading</th>
                <th>Body</th>
                <th>Score</th>
              </tr>
            </thead>
            <tbody>
              {terms.slice(0, 8).map(([term, info]) => (
                <tr key={term}>
                  <td className="mono"><strong>{term}</strong></td>
                  <td className="num">{Number(info.idf).toFixed(2)}</td>
                  <td className="num">{info.title_tf}</td>
                  <td className="num">{info.heading_tf}</td>
                  <td className="num">{info.body_tf}</td>
                  <td className="num"><strong>{Number(info.score).toFixed(3)}</strong></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
