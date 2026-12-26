import React, { useEffect, useState } from "react";
import { api } from "../api.js";
import { IconRefresh } from "./Icons.jsx";

function GroupedBarChart({ rows, k }) {
  if (!rows?.length) return null;
  const metrics = [
    { key: `recall_at_${k}`, label: `Recall@${k}` },
    { key: "mrr", label: "MRR" },
    { key: `ndcg_at_${k}`, label: `NDCG@${k}` },
  ];
  const colors = ["#64748b", "#0d9488", "#2563eb"];

  return (
    <div className="chart-wrap">
      <div className="chart-legend">
        {rows.map((r, i) => (
          <span key={r.retriever} className="legend-item">
            <span className="legend-swatch" style={{ background: colors[i % colors.length] }} />
            {r.retriever}
          </span>
        ))}
      </div>
      <div className="bar-groups">
        {metrics.map((m) => (
          <div key={m.key} className="bar-group">
            <div className="bar-pair">
              {rows.map((r, i) => {
                const val = Number(r[m.key] || 0);
                return (
                  <div key={r.retriever} className="bar-col" title={`${r.retriever}: ${val.toFixed(4)}`}>
                    <span className="bar-val num">{val.toFixed(2)}</span>
                    <div className="bar-track-v">
                      <div
                        className="bar-fill-v"
                        style={{ height: `${Math.max(4, val * 100)}%`, background: colors[i % colors.length] }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="bar-group-label">{m.label}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function DashboardView({ onNotify, onIndexRebuilt }) {
  const [health, setHealth] = useState(null);
  const [metrics, setMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [job, setJob] = useState(null);
  const [rebuilding, setRebuilding] = useState(false);

  const loadData = async () => {
    setLoading(true);
    setError("");
    try {
      const [h, m] = await Promise.all([api.health(), api.metrics()]);
      setHealth(h);
      setMetrics(m);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  useEffect(() => {
    if (!job || (job.status !== "queued" && job.status !== "running")) return;
    const interval = setInterval(async () => {
      try {
        const status = await api.jobStatus(job.id);
        setJob(status);
        if (status.status === "completed") {
          setRebuilding(false);
          onNotify?.(status.message || "Index rebuild completed", "success");
          await loadData();
          onIndexRebuilt?.();
        } else if (status.status === "failed") {
          setRebuilding(false);
          onNotify?.(status.message || "Index rebuild failed", "error");
        }
      } catch {
        clearInterval(interval);
        setRebuilding(false);
      }
    }, 1500);
    return () => clearInterval(interval);
  }, [job]);

  const triggerRebuild = async () => {
    setRebuilding(true);
    try {
      const res = await api.reindex();
      setJob({ id: res.job_id, status: res.status, message: res.message });
      onNotify?.("Background index rebuild started", "info");
    } catch (err) {
      setRebuilding(false);
      onNotify?.(`Failed to start rebuild: ${err.message}`, "error");
    }
  };

  if (loading) {
    return (
      <div className="page-stack">
        <div className="panel"><div className="skeleton-line wide" /><div className="skeleton-line" /><div className="skeleton-line short" /></div>
      </div>
    );
  }

  if (error) {
    return <div className="panel error-box" role="alert"><strong>Could not load dashboard:</strong> {error}</div>;
  }

  const idx = metrics?.index || {};
  const build = metrics?.build || {};
  const cache = metrics?.cache || {};
  const evalData = metrics?.evaluation;
  const ragEval = metrics?.rag_evaluation;
  const bench = metrics?.benchmark;
  const k = evalData?.k || 5;
  const byVer = Object.entries(idx.docs_by_version || {});
  const maxVerDocs = Math.max(1, ...byVer.map(([, c]) => c));
  const maxLat = Math.max(1, ...(evalData?.results || []).map((r) => Number(r.p95_latency_ms || 0)));

  return (
    <div className="page-stack">
      <div className="page-header">
        <div>
          <h2>Analytics &amp; Operations</h2>
          <p className="muted">Live backend health, corpus stats, verified retrieval evaluations, and index management.</p>
        </div>
        <div className="header-left">
          <button type="button" className="btn btn-ghost btn-sm" onClick={loadData}>
            <IconRefresh /> Refresh
          </button>
          <button type="button" className="btn btn-primary btn-sm" onClick={triggerRebuild} disabled={rebuilding}>
            <IconRefresh /> {rebuilding ? "Rebuilding…" : "Rebuild Index"}
          </button>
        </div>
      </div>

      {job && (
        <div className={`panel job-banner job-${job.status}`}>
          <div>
            <strong>Index Job</strong> <span className="mono muted">({job.id.slice(0, 8)})</span>: {job.message}
          </div>
          <span className={`badge ${job.status === "completed" ? "badge-green" : job.status === "failed" ? "badge-warn" : "badge-accent"}`}>
            {job.status}
          </span>
        </div>
      )}

      <div className="kpi-grid">
        <div className="kpi-card">
          <span className="kpi-label">Indexed Sections</span>
          <strong className="kpi-val num">{(idx.total_docs ?? 0).toLocaleString()}</strong>
          <span className="kpi-sub">Python {(idx.versions || []).join(", ") || "—"}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Vocabulary Terms</span>
          <strong className="kpi-val num">{(idx.vocab_size ?? 0).toLocaleString()}</strong>
          <span className="kpi-sub">{build.trie_terms ?? 0} Trie autocomplete terms</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Vector Embeddings</span>
          <strong className="kpi-val num">{build.vector_dim ? `${build.vector_dim}d` : "—"}</strong>
          <span className="kpi-sub">{build.embedding_provider || health?.embedding_provider} · {health?.vector_backend}</span>
        </div>
        <div className="kpi-card">
          <span className="kpi-label">Cache Hit Rate</span>
          <strong className="kpi-val num">{((cache.hit_rate || 0) * 100).toFixed(1)}%</strong>
          <span className="kpi-sub">{cache.hits ?? 0} hits / {cache.misses ?? 0} misses</span>
        </div>
      </div>

      <div className="dash-two-col">
        <section className="panel">
          <h3 className="subsection-heading" style={{ marginTop: 0 }}>Retrieval Quality (K={k})</h3>
          {evalData?.results ? (
            <GroupedBarChart rows={evalData.results} k={k} />
          ) : (
            <div className="empty-inline">Run <code>python scripts/evaluate.py</code> to generate retrieval metrics.</div>
          )}
        </section>

        <section className="panel">
          <h3 className="subsection-heading" style={{ marginTop: 0 }}>Corpus Distribution by Version</h3>
          <div className="hbar-list">
            {byVer.map(([ver, count]) => (
              <div key={ver} className="hbar-row">
                <span className="hbar-label">Python {ver}</span>
                <div className="hbar-track">
                  <div className="hbar-fill fill-blue" style={{ width: `${(count / maxVerDocs) * 100}%` }} />
                </div>
                <span className="hbar-val num">{count}</span>
              </div>
            ))}
          </div>

          <div className="divider" />
          <h4 className="mini-title">Latency Comparison (p95 ms)</h4>
          <div className="hbar-list">
            {(evalData?.results || []).map((r) => (
              <div key={r.retriever} className="hbar-row">
                <span className="hbar-label">{r.retriever}</span>
                <div className="hbar-track">
                  <div className="hbar-fill fill-teal" style={{ width: `${Math.max(4, (Number(r.p95_latency_ms) / maxLat) * 100)}%` }} />
                </div>
                <span className="hbar-val num">{Number(r.p95_latency_ms).toFixed(1)} ms</span>
              </div>
            ))}
          </div>
        </section>
      </div>

      {evalData?.results && (
        <section className="panel">
          <h3 className="subsection-heading" style={{ marginTop: 0 }}>
            Verified Evaluation Table ({evalData.results[0]?.query_count} curated queries, K={k})
          </h3>
          <div className="table-scroll">
            <table className="metrics-table">
              <thead>
                <tr>
                  <th>Retriever</th>
                  <th>Precision@{k}</th>
                  <th>Recall@{k}</th>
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
                    <td className="num">{Number(r[`precision_at_${k}`]).toFixed(4)}</td>
                    <td className="num">{Number(r[`recall_at_${k}`]).toFixed(4)}</td>
                    <td className="num"><strong>{Number(r.mrr).toFixed(4)}</strong></td>
                    <td className="num">{Number(r[`ndcg_at_${k}`]).toFixed(4)}</td>
                    <td className="num">{Number(r.p50_latency_ms).toFixed(2)}</td>
                    <td className="num">{Number(r.p95_latency_ms).toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <div className="dash-two-col">
        <section className="panel">
          <h3 className="subsection-heading" style={{ marginTop: 0 }}>System Health &amp; Telemetry</h3>
          <dl className="kv-list">
            <div><dt>API Status</dt><dd><span className="badge badge-green">{health?.status || "unknown"}</span></dd></div>
            <div><dt>App Version</dt><dd className="mono">{health?.version || "—"}</dd></div>
            <div><dt>Ollama LLM</dt><dd><span className={`badge ${health?.ollama_available ? "badge-green" : "badge-neutral"}`}>{health?.ollama_available ? "Connected" : "Offline (Extractive Mode)"}</span></dd></div>
            <div><dt>Build Time</dt><dd className="num">{build.total_build_seconds ? `${build.total_build_seconds}s` : "—"}</dd></div>
            {bench?.concurrent_hybrid_8_workers && (
              <div><dt>8-Worker Throughput</dt><dd className="num">{bench.concurrent_hybrid_8_workers.throughput_rps} req/s</dd></div>
            )}
            {bench?.autocomplete_trie && (
              <div><dt>Trie Autocomplete Avg</dt><dd className="num">{bench.autocomplete_trie.avg_ms} ms</dd></div>
            )}
          </dl>
        </section>

        <section className="panel">
          <h3 className="subsection-heading" style={{ marginTop: 0 }}>RAG Citation Verification</h3>
          {ragEval ? (
            <dl className="kv-list">
              <div><dt>Eval Test Cases</dt><dd className="num">{ragEval.total_cases}</dd></div>
              <div><dt>Grounded Pass Rate</dt><dd><span className="badge badge-green num">{(ragEval.retrieval_grounded_pass_rate * 100).toFixed(1)}%</span></dd></div>
              <div><dt>Citation Integrity</dt><dd><span className="badge badge-green num">{(ragEval.citation_integrity_rate * 100).toFixed(1)}%</span></dd></div>
            </dl>
          ) : (
            <div className="empty-inline">No RAG evaluation report found.</div>
          )}
        </section>
      </div>
    </div>
  );
}
