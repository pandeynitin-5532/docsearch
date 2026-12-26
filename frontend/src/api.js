const API_BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/$/, "");

async function request(path, options = {}) {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), options.timeoutMs || 30000);
  try {
    const resp = await fetch(`${API_BASE}${path}`, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      signal: controller.signal,
      ...options,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const msg =
        typeof data.detail === "string"
          ? data.detail
          : Array.isArray(data.detail)
            ? data.detail.map((d) => d.msg).join(", ")
            : data.error || `Request failed (${resp.status})`;
      throw new Error(msg);
    }
    return data;
  } catch (err) {
    if (err.name === "AbortError") {
      throw new Error("Request timed out. Verify the backend server is running.");
    }
    throw err;
  } finally {
    clearTimeout(timeoutId);
  }
}

export const api = {
  meta: () => request("/api/meta"),
  health: () => request("/api/health"),
  metrics: () => request("/api/metrics"),
  search: (payload) => request("/api/search", { method: "POST", body: JSON.stringify(payload) }),
  autocomplete: (q, limit = 8) =>
    request(`/api/autocomplete?q=${encodeURIComponent(q)}&limit=${limit}`),
  rag: (payload) => request("/api/rag", { method: "POST", body: JSON.stringify(payload), timeoutMs: 60000 }),
  compare: (payload) => request("/api/compare", { method: "POST", body: JSON.stringify(payload) }),
  availability: (feature) =>
    request("/api/availability", { method: "POST", body: JSON.stringify({ feature }) }),
  history: (limit = 50) => request(`/api/history?limit=${limit}`),
  clearHistory: () => request("/api/history", { method: "DELETE" }),
  reindex: () => request("/api/reindex", { method: "POST" }),
  jobStatus: (jobId) => request(`/api/jobs/${encodeURIComponent(jobId)}`),
};
