import React, { useEffect, useState, useCallback } from "react";
import { api } from "./api.js";
import CameraFeed from "./components/CameraFeed.jsx";
import StatusBar from "./components/StatusBar.jsx";
import IncidentCard from "./components/IncidentCard.jsx";
import IncidentDetail from "./components/IncidentDetail.jsx";

const POLL_INTERVAL = 3000; // ms

export default function App() {
  const [status, setStatus] = useState(null);
  const [statusError, setStatusError] = useState(false);
  const [incidents, setIncidents] = useState([]);
  const [selected, setSelected] = useState(null);

  const fetchStatus = useCallback(async () => {
    try {
      const s = await api.status();
      setStatus(s);
      setStatusError(false);
    } catch {
      setStatusError(true);
    }
  }, []);

  const fetchIncidents = useCallback(async () => {
    try {
      const list = await api.incidents(30);
      setIncidents(list);
      // Refresh selected incident if it changed
      if (selected) {
        const fresh = list.find((i) => i.incident_id === selected.incident_id);
        if (fresh) setSelected(fresh);
      }
    } catch {
      // silently skip
    }
  }, [selected]);

  useEffect(() => {
    fetchStatus();
    fetchIncidents();
    const timer = setInterval(() => {
      fetchStatus();
      fetchIncidents();
    }, POLL_INTERVAL);
    return () => clearInterval(timer);
  }, [fetchStatus, fetchIncidents]);

  function handleAcknowledged(updated) {
    setIncidents((prev) =>
      prev.map((i) => (i.incident_id === updated.incident_id ? updated : i))
    );
    setSelected(updated);
  }

  const activeCount = incidents.filter((i) => i.status === "active").length;

  return (
    <div className="layout">
      {/* ── Header ─────────────────────────────────────────────── */}
      <header>
        <span style={{ fontSize: 20 }}>🛡️</span>
        <div>
          <div className="logo">RoadGuard AI</div>
          <div className="subtitle">PROTOTYPE · ANOMALY DETECTION DASHBOARD</div>
        </div>
        <div className={`status-pill ${statusError ? "error" : "ok"}`}>
          {statusError ? "OFFLINE" : "ONLINE"}
        </div>
        {activeCount > 0 && (
          <div
            style={{
              marginLeft: 12,
              background: "var(--accent2)",
              color: "#fff",
              padding: "4px 10px",
              borderRadius: 4,
              fontSize: 11,
              fontWeight: 700,
              animation: "pulse 1.5s infinite",
            }}
          >
            {activeCount} ACTIVE ALERT{activeCount > 1 ? "S" : ""}
          </div>
        )}
      </header>

      {/* ── Main Panel ─────────────────────────────────────────── */}
      <main className="main-panel">
        <CameraFeed isOnline={!statusError} />

        <div className="card">
          <div className="card-title">System Status</div>
          <StatusBar status={status} error={statusError} />
        </div>

        <IncidentDetail
          incident={selected}
          onAcknowledged={handleAcknowledged}
        />
      </main>

      {/* ── Sidebar ────────────────────────────────────────────── */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <h2>Recent Incidents</h2>
          <button className="refresh-btn" onClick={fetchIncidents}>
            ↻ Refresh
          </button>
        </div>
        <div className="incident-list">
          {incidents.length === 0 ? (
            <div className="empty-state">
              <div className="empty-icon">✅</div>
              No incidents detected yet
            </div>
          ) : (
            incidents.map((inc) => (
              <IncidentCard
                key={inc.incident_id}
                incident={inc}
                selected={selected?.incident_id === inc.incident_id}
                onClick={() => setSelected(inc)}
              />
            ))
          )}
        </div>
      </aside>
    </div>
  );
}
