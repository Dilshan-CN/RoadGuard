import React from "react";

export default function StatusBar({ status, error }) {
  const uptime = status
    ? `${Math.floor(status.uptime_seconds / 60)}m ${Math.round(status.uptime_seconds % 60)}s`
    : "–";

  return (
    <div className="status-grid">
      <div className="stat-box">
        <div className="stat-label">System</div>
        <div className="stat-value" style={{ color: error ? "var(--accent2)" : "var(--safe)" }}>
          {error ? "OFFLINE" : "ONLINE"}
        </div>
        <div className="stat-sub">Uptime: {uptime}</div>
      </div>
      <div className="stat-box">
        <div className="stat-label">Model</div>
        <div className="stat-value" style={{ fontSize: 14, marginTop: 4 }}>
          {status?.model ?? "–"}
        </div>
        <div className="stat-sub">Device: {status?.device ?? "–"}</div>
      </div>
      <div className="stat-box">
        <div className="stat-label">Incidents</div>
        <div className="stat-value">{status?.incident_count ?? 0}</div>
        <div className="stat-sub">Total detected</div>
      </div>
      <div className="stat-box">
        <div className="stat-label">Threshold</div>
        <div className="stat-value">{status?.incident_threshold ?? "–"}</div>
        <div className="stat-sub">Score to trigger</div>
      </div>
    </div>
  );
}
