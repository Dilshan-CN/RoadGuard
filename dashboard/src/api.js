const BASE = "/api";

async function apiFetch(path, options = {}) {
  try {
    const res = await fetch(`${BASE}${path}`, options);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } catch (err) {
    console.error(`API error [${path}]:`, err);
    throw err;
  }
}

export const api = {
  health: () => apiFetch("/health"),
  status: () => apiFetch("/system/status"),
  incidents: (limit = 20) => apiFetch(`/incidents?limit=${limit}`),
  incident: (id) => apiFetch(`/incidents/${id}`),
  acknowledge: (id) =>
    apiFetch(`/incidents/${id}/acknowledge`, { method: "POST" }),
};
