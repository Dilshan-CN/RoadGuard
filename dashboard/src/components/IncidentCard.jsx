import React from "react";

function formatTime(iso) {
  try {
    const d = new Date(iso + "Z");
    return d.toLocaleTimeString();
  } catch {
    return iso;
  }
}

export default function IncidentCard({ incident, selected, onClick }) {
  const isAck = incident.status === "acknowledged";
  return (
    <div
      className={`incident-card ${isAck ? "acknowledged" : "active"} ${selected ? "selected" : ""}`}
      onClick={onClick}
      style={selected ? { borderColor: "var(--accent)", background: "var(--surface)" } : {}}
    >
      <div className="inc-header">
        <span className={`inc-type ${isAck ? "acknowledged" : ""}`}>
          {incident.incident_type.replace("_", " ")}
        </span>
        <span className="inc-score">⚡ {incident.score}</span>
      </div>
      <div className="inc-id">#{incident.incident_id}</div>
      <div className="inc-time">{formatTime(incident.timestamp)}</div>
      {incident.signals?.length > 0 && (
        <div className="inc-signals">
          {incident.signals.map((s) => (
            <span key={s} className="signal-tag">{s}</span>
          ))}
        </div>
      )}
    </div>
  );
}
