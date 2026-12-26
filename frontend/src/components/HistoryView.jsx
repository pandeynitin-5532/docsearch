import React, { useMemo, useState } from "react";
import { IconSearch, IconTrash } from "./Icons.jsx";

export default function HistoryView({ items, loading, onSelect, onClear, onRefresh }) {
  const [filter, setFilter] = useState("");

  const filtered = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (item) =>
        item.query.toLowerCase().includes(q) ||
        item.mode.toLowerCase().includes(q) ||
        item.version.toLowerCase().includes(q)
    );
  }, [items, filter]);

  return (
    <div className="page-stack">
      <div className="page-header">
        <div>
          <h2>Search History</h2>
          <p className="muted">Persisted in the backend relational database. Click any query to re-run it immediately.</p>
        </div>
        <div className="header-left">
          <button type="button" className="btn btn-ghost btn-sm" onClick={onRefresh}>Refresh</button>
          {items.length > 0 && (
            <button type="button" className="btn btn-danger-ghost btn-sm" onClick={onClear}>
              <IconTrash /> Clear all
            </button>
          )}
        </div>
      </div>

      <section className="panel">
        <div className="history-filter">
          <IconSearch size={16} />
          <input
            type="text"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter history by query, mode, or version…"
            aria-label="Filter search history"
          />
        </div>

        {loading ? (
          <div style={{ marginTop: 12 }}><div className="skeleton-line wide" /><div className="skeleton-line" /></div>
        ) : filtered.length === 0 ? (
          <div className="empty-inline">
            {items.length === 0 ? "No searches recorded yet. Run a query from Search & RAG." : "No history entries match your filter."}
          </div>
        ) : (
          <div className="table-scroll" style={{ marginTop: 10 }}>
            <table className="metrics-table history-table">
              <thead>
                <tr>
                  <th>Query</th>
                  <th>Mode</th>
                  <th>Version</th>
                  <th>Hits</th>
                  <th>Latency</th>
                  <th>Timestamp</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map((item) => (
                  <tr key={item.id} className="clickable-row" onClick={() => onSelect(item)}>
                    <td><strong>{item.query}</strong></td>
                    <td><span className="cat-chip">{item.mode}</span></td>
                    <td className="mono">{item.version}</td>
                    <td className="num">{item.result_count}</td>
                    <td className="num">{item.latency_ms} ms</td>
                    <td className="muted num">{new Date(item.created_at).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
