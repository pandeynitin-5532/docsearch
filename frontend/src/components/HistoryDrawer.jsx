import React from "react";

export default function HistoryDrawer({ open, items, onClose, onSelect, onClear }) {
  if (!open) return null;
  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside className="drawer" onClick={(e) => e.stopPropagation()} aria-label="Search history">
        <div className="drawer-head">
          <h3>Search History</h3>
          <div className="header-left">
            {items.length > 0 && (
              <button type="button" className="btn btn-ghost btn-sm" onClick={onClear}>
                Clear
              </button>
            )}
            <button type="button" className="icon-btn" onClick={onClose} aria-label="Close history">✕</button>
          </div>
        </div>
        {items.length === 0 ? (
          <div className="empty-inline">No searches recorded yet.</div>
        ) : (
          <ul className="history-list">
            {items.map((item) => (
              <li key={item.id}>
                <button
                  type="button"
                  className="history-item"
                  onClick={() => {
                    onSelect(item);
                    onClose();
                  }}
                >
                  <div className="history-q">{item.query}</div>
                  <div className="history-meta">
                    {item.mode} · py:{item.version} · {item.result_count} hits · {item.latency_ms} ms
                  </div>
                </button>
              </li>
            ))}
          </ul>
        )}
      </aside>
    </div>
  );
}
