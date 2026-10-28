import React from "react";

export default function CameraFeed({ isOnline }) {
  return (
    <div className="camera-area">
      <span className="camera-corner tl" />
      <span className="camera-corner tr" />
      <span className="camera-corner bl" />
      <span className="camera-corner br" />

      {isOnline && <div className="live-badge">● LIVE</div>}

      <div className="camera-placeholder">
        <span className="camera-icon">📷</span>
        <div style={{ fontSize: 12, marginBottom: 4 }}>
          {isOnline
            ? "Camera stream active via run.py"
            : "Camera offline – start run.py to begin detection"}
        </div>
        <div style={{ fontSize: 10, color: "var(--text-muted)" }}>
          OpenCV preview window runs separately
        </div>
      </div>
    </div>
  );
}
