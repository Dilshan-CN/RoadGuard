import React, { useState } from "react";
import { api } from "../api.js";

function Row({ label, value }) {
  return (
    <div className="detail-row">
      <span className="detail-label">{label}</span>
      <span className="detail-value">{value}</span>
    </div>
  );
}

export default function IncidentDetail({ incident, onAcknowledged }) {
  const [simResult, setSimResult] = useState(null);
  const [loading, setLoading] = useState(false);

  if (!incident) {
    return (
      <div className="card">
        <div className="card-title">Incident Detail</div>
        <div className="empty-state">
          <div className="empty-icon">🔍</div>
          Select an incident to view details
        </div>
      </div>
    );
  }

  const isAck = incident.status === "acknowledged";

  async function handleAcknowledge() {
    setLoading(true);
    try {
      const updated = await api.acknowledge(incident.incident_id);
      onAcknowledged(updated);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  }

  function simulateDispatch(type) {
    setSimResult(`[SIMULATED] ${type} notified for incident #${incident.incident_id}`);
    setTimeout(() => setSimResult(null), 4000);
  }

  const scoreStr = Object.entries(incident.score_breakdown || {})
    .map(([k, v]) => `${k}: +${v}`)
    .join(", ") || `total: ${incident.score}`;

  return (
    <>
      <div className="card incident-detail">
        <div className="card-title">Incident Detail</div>
        <Row label="ID" value={`#${incident.incident_id}`} />
        <Row label="Type" value={incident.incident_type.replace(/_/g, " ").toUpperCase()} />
        <Row label="Score" value={`${incident.score} pts`} />
        <Row label="Breakdown" value={scoreStr} />
        <Row label="Status" value={incident.status} />
        <Row label="Frame" value={`#${incident.frame_number}`} />
        <Row label="Tracks involved" value={incident.involved_track_ids?.join(", ") || "–"} />
        <Row label="Time" value={new Date(incident.timestamp + "Z").toLocaleString()} />

        {incident.frame_path && (
          <>
            <div style={{ marginTop: 10, fontSize: 10, color: "var(--text-muted)" }}>
              Evidence frame saved: {incident.frame_path}
            </div>
            <img
              src={`/api/incidents/${incident.incident_id}/frame`}
              alt="Evidence frame"
              className="evidence-img"
              onError={(e) => { e.target.style.display = "none"; }}
            />
          </>
        )}
      </div>

      <div className="alert-section">
        <div className="alert-title">⚠️ Simulated Emergency Actions</div>
        <p className="sim-note">No real calls are made. Prototype only.</p>

        <button
          className="alert-btn police"
          onClick={() => simulateDispatch("Police")}
          disabled={isAck}
        >
          🚔 Notify Police (Sim)
        </button>
        <button
          className="alert-btn ambulance"
          onClick={() => simulateDispatch("Ambulance")}
          disabled={isAck}
        >
          🚑 Notify Ambulance (Sim)
        </button>
        <button
          className="alert-btn ack"
          onClick={handleAcknowledge}
          disabled={isAck || loading}
        >
          {isAck ? "✓ Acknowledged" : loading ? "..." : "✓ Acknowledge Incident"}
        </button>

        {simResult && (
          <div style={{ fontSize: 10, color: "var(--safe)", marginTop: 4, textAlign: "center" }}>
            {simResult}
          </div>
        )}
      </div>
    </>
  );
}
