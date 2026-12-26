import React from "react";

export default function MetricsModal({ open, metrics, onClose }) {
  if (!open) return null;
  const idx = metrics?.index || {};
  const build = metrics?.build || {};
  const cache = metrics?.cache || {};
  const evalData = metrics?.evaluation;
  const k = evalData?.k || 5;

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Index and evaluation metrics">
        <div className="drawer-head">
          <h3>Index Stats & Verified Evaluation</h3>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close metrics">✕</button>
        </div>

        <div className="stat-grid">
          <div className="stat-card">
            <div className="stat-val">{idx.total_docs ?? 0}</div>
            <div className="stat-lbl">Indexed Sections</div>
          </div>
          <div className="stat-card">
            <div className="stat-val">{idx.vocab_size ?? 0}</div>
            <div className="stat-lbl">Inverted Index Terms</div>
          </div>
          <div className="stat-card">
            <div className="stat-val">{build.vector_dim ?? 0}</div>
            <div className="stat-lbl">Vector Dimensions</div>
          </div>
          <div className="stat-card">
            <div className="stat-val">{((cache.hit_rate || 0) * 100).toFixed(0)}%</div>
            <div className="stat-lbl">Cache Hit Rate</div>
          </div>
        </div>

        {evalData?.results ? (
          <>
            <h4 className="subsection-heading">
              Retrieval Quality Comparison ({evalData.results[0]?.query_count} verified queries, K={k})
            </h4>
            <div className="table-scroll">
              <table className="metrics-table">
                <thead>
                  <tr>
                    <th>Retriever</th>
                    <th>P@{k}</th>
                    <th>R@{k}</th>
                    <th>MRR</th>
                    <th>NDCG@{k}</th>
                    <th>p50 (ms)</th>
                    <th>p95 (ms)</th>
                  </tr>
                </thead>
                <tbody>
                  {evalData.results.map((r) => (
                    <tr key={r.retriever}>
                      <td><strong>{r.retriever}</strong></td>
                      <td>{Number(r[`precision_at_${k}`]).toFixed(4)}</td>
                      <td>{Number(r[`recall_at_${k}`]).toFixed(4)}</td>
                      <td>{Number(r.mrr).toFixed(4)}</td>
                      <td>{Number(r[`ndcg_at_${k}`]).toFixed(4)}</td>
                      <td>{Number(r.p50_latency_ms).toFixed(2)}</td>
                      <td>{Number(r.p95_latency_ms).toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        ) : (
          <div className="empty-inline">
            No evaluation report generated yet. Run <code>python scripts/evaluate.py</code>.
          </div>
        )}
      </div>
    </div>
  );
}
