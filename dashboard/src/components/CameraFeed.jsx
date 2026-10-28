import React, { useState } from "react";

export default function CameraFeed({ isOnline }) {
  const [streamError, setStreamError] = useState(false);
  const [sizeMode, setSizeMode] = useState("standard"); // 'compact' | 'standard' | 'wide'

  return (
    <div className="camera-card">
      {/* ── Console Header ───────────────────────────────────── */}
      <div className="camera-header">
        <div className="camera-header-left">
          <span className="camera-header-title">
            <span>📹</span>
            <span>MONITOR 01</span>
          </span>
          <span className="camera-tag">Road View</span>
          <span className="camera-tag">1280 × 720</span>
        </div>

        <div className="camera-header-actions">
          <button
            type="button"
            id="cam-btn-compact"
            className={`size-btn ${sizeMode === "compact" ? "active" : ""}`}
            onClick={() => setSizeMode("compact")}
          >
            Compact
          </button>
          <button
            type="button"
            id="cam-btn-standard"
            className={`size-btn ${sizeMode === "standard" ? "active" : ""}`}
            onClick={() => setSizeMode("standard")}
          >
            Standard
          </button>
          <button
            type="button"
            id="cam-btn-wide"
            className={`size-btn ${sizeMode === "wide" ? "active" : ""}`}
            onClick={() => setSizeMode("wide")}
          >
            Full Width
          </button>
        </div>
      </div>

      {/* ── Video Viewport ───────────────────────────────────── */}
      {/*
        camera-body is a plain block div (no flex).
        camera-area is a block child with aspect-ratio: 16/9.
        aspect-ratio works correctly on block elements inside block containers.
      */}
      <div className="camera-body">
        <div className={`camera-area size-${sizeMode}`}>
          {/* Corner brackets */}
          <span className="camera-corner tl" />
          <span className="camera-corner tr" />
          <span className="camera-corner bl" />
          <span className="camera-corner br" />

          {/* LIVE badge */}
          {isOnline && !streamError && (
            <div className="live-badge">
              <span className="blink-dot" />
              <span>LIVE</span>
            </div>
          )}

          {/* Stream or placeholder */}
          {isOnline && !streamError ? (
            <img
              src="http://127.0.0.1:8000/api/video_feed"
              alt="Live Detection Stream"
              onError={() => setStreamError(true)}
              onLoad={() => setStreamError(false)}
              style={{
                position: "absolute",
                inset: 0,
                width: "100%",
                height: "100%",
                objectFit: "contain",
                display: "block",
                background: "#000",
              }}
            />
          ) : (
            <div className="camera-placeholder">
              <span className="camera-icon">📹</span>
              <div style={{ fontSize: 13, fontWeight: 600, color: "var(--text)", marginBottom: 4 }}>
                {isOnline ? "Connecting to video stream…" : "Camera Stream Offline"}
              </div>
              <div style={{ fontSize: 11, color: "var(--text-muted)", marginBottom: 12 }}>
                Run{" "}
                <code style={{ color: "var(--accent)", background: "rgba(255,255,255,0.06)", padding: "2px 6px", borderRadius: 3 }}>
                  python run.py --loop
                </code>{" "}
                to start the feed
              </div>
              <div style={{ fontSize: 10, color: "var(--text-muted)" }}>
                Real-time YOLOv8 detection · centroid tracking · anomaly scoring
              </div>
            </div>
          )}
        </div>
      </div>

      {/* ── Console Footer ───────────────────────────────────── */}
      <div className="camera-footer">
        <div>
          <span style={{ color: isOnline ? "var(--safe)" : "var(--text-muted)" }}>●</span>{" "}
          {isOnline ? "FEED CONNECTED · 30 FPS" : "STANDBY · WAITING FOR RUN.PY"}
        </div>
        <div>SOURCE: videoplayback.mp4</div>
      </div>
    </div>
  );
}
