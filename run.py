"""
run.py – RoadGuard AI main entry point.

Usage:
  python run.py                    # webcam (default)
  python run.py --source video.mp4 # video file
  python run.py --source 0         # explicit webcam index
  python run.py --no-display       # headless (no OpenCV window)
  python run.py --help

The script:
  1. Opens the camera/video via OpenCV
  2. Runs YOLO detection on every frame
  3. Passes detections through the incident engine
  4. Shows an annotated OpenCV window (unless --no-display)
  5. Posts incidents to the in-memory DB for the FastAPI dashboard
"""

from __future__ import annotations

import argparse
import sys
import signal
import threading
from pathlib import Path

import cv2
import numpy as np
import uvicorn

# ── make sure the project root is on sys.path ──────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from ai.detector import Detector
from ai.incident_engine import IncidentEngine
from backend.database.database import get_db
from backend.frame_stream import update_frame
from core.config import get_config
from core.logger import get_logger
from core.models import Incident

logger = get_logger(__name__)

# Colour palette for bounding boxes per class
_COLOURS = {
    # Road vehicles
    "bicycle":    (50,  205, 50),   # lime green
    "car":        (0,   200, 255),  # cyan-yellow
    "truck":      (0,   140, 255),  # deep orange-blue
    "bus":        (0,   100, 200),  # steel blue
    "motorcycle": (180, 80,  255),  # purple
    # Person
    "person":     (80,  255, 130),  # mint green
    # Non-road transportation
    "train":      (255, 165, 0),    # orange
    "boat":       (64,  164, 223),  # sea blue
    "airplane":   (200, 200, 255),  # light lavender
}
_DEFAULT_COLOUR = (200, 200, 200)


def draw_frame(
    frame: np.ndarray,
    tracked: dict,
    incident: "Incident | None",
    fps: float,
) -> np.ndarray:
    """Annotate frame with bounding boxes and status."""
    out = frame.copy()

    for tid, obj in tracked.items():
        b = obj.bbox
        colour = _COLOURS.get(obj.class_name, _DEFAULT_COLOUR)
        cv2.rectangle(out, (int(b.x1), int(b.y1)), (int(b.x2), int(b.y2)), colour, 2)
        label = f"{obj.class_name} #{tid}"
        cv2.putText(
            out, label, (int(b.x1), int(b.y1) - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA
        )

    # FPS overlay
    cv2.putText(
        out, f"FPS: {fps:.1f}", (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1, cv2.LINE_AA
    )

    # Incident overlay
    if incident:
        overlay_text = f"INCIDENT: {incident.incident_type.value.upper()}  score={incident.score:.0f}"
        cv2.rectangle(out, (0, 0), (out.shape[1], 50), (0, 0, 180), -1)
        cv2.putText(
            out, overlay_text, (10, 34),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA
        )

    return out


def start_backend(host: str, port: int) -> None:
    """Start FastAPI server in a daemon thread."""
    from backend.main import app
    uvicorn.run(app, host=host, port=port, log_level="warning")


class CameraReader:
    """
    Decouples webcam reading from inference.
    Continuously reads frames in a background thread and keeps only the latest.
    If inference is slow, older frames are dropped.
    """
    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self.lock = threading.Lock()
        self.latest_frame = None
        self.ret = True  # Assume true until actual read fails
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while not self.stopped.is_set():
            ret, frame = self.cap.read()
            with self.lock:
                self.ret = ret
                if ret:
                    self.latest_frame = frame
            if not ret:
                break

    def read(self):
        with self.lock:
            if self.latest_frame is not None:
                f = self.latest_frame
                self.latest_frame = None
                return self.ret, f
            return self.ret, None

    def stop(self):
        self.stopped.set()
        self.thread.join(timeout=1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="RoadGuard AI")
    parser.add_argument(
        "--source", default=None,
        help="Camera index (e.g. 0) or path to video file. "
             "Defaults to config.yaml camera.source."
    )
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV window")
    parser.add_argument("--no-backend", action="store_true", help="Skip FastAPI server")
    parser.add_argument("--loop", action="store_true", help="Loop video file when end is reached")
    args = parser.parse_args()

    cfg = get_config()
    cam_cfg = cfg.camera
    backend_cfg = cfg.backend

    # Resolve source
    source_raw = args.source or cam_cfg.get("source", 0)
    try:
        source = int(source_raw)
    except (ValueError, TypeError):
        source = str(source_raw)

    # ── Start backend ────────────────────────────────────────────────────────
    if not args.no_backend:
        bhost = backend_cfg.get("host", "127.0.0.1")
        bport = int(backend_cfg.get("port", 8000))
        logger.info("Starting FastAPI backend on http://%s:%d", bhost, bport)
        t = threading.Thread(target=start_backend, args=(bhost, bport), daemon=True)
        t.start()

    # ── Open video source ────────────────────────────────────────────────────
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error("Cannot open video source: %s", source)
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg.get("width", 1280))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg.get("height", 720))

    logger.info("Video source opened: %s", source)

    # ── Load YOLO detector ───────────────────────────────────────────────────
    detector = Detector()

    # ── DB reference for incident storage ───────────────────────────────────
    db = get_db()

    def on_incident(incident: Incident) -> None:
        db.add_sync(incident)

    # ── Incident engine ──────────────────────────────────────────────────────
    engine = IncidentEngine(on_incident=on_incident)

    # ── FPS tracking ─────────────────────────────────────────────────────────
    import time
    prev_time = time.monotonic()
    fps = 0.0

    # ── Signal handler for clean exit ─────────────────────────────────────────
    running = True

    def _stop(sig, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    logger.info("Pipeline running. Press Q in the OpenCV window or Ctrl+C to quit.")

    last_incident: "Incident | None" = None
    last_incident_time: float = 0.0
    is_video_file = isinstance(source, str) and Path(source).is_file()
    cam_reader = CameraReader(cap) if not is_video_file else None

    while running:
        if is_video_file:
            ret, frame = cap.read()
            if not ret:
                if args.loop:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                logger.info("End of video stream reached.")
                break
        else:
            ret, frame = cam_reader.read()
            if not ret and frame is None:
                logger.info("End of stream or read error.")
                break
            
            if frame is None:
                time.sleep(0.01)
                continue

        # Detect
        detections = detector.detect(frame)

        # Process through engine
        tracked, incident = engine.process_frame(frame, detections)

        if incident:
            last_incident = incident
            last_incident_time = time.monotonic()

        # Clear incident overlay after 3 seconds (wall-clock)
        if last_incident and (time.monotonic() - last_incident_time) > 3.0:
            last_incident = None

        # FPS
        now = time.monotonic()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        # Log effective pipeline FPS every 30 processed frames
        if engine.frame_number % 30 == 0:
            logger.info("Effective pipeline FPS: %.1f", fps)

        # Prepare annotated frame for stream & display
        annotated = draw_frame(frame, tracked, last_incident, fps)
        update_frame(annotated)

        # Display
        if not args.no_display:
            cv2.imshow("RoadGuard AI", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    if cam_reader:
        cam_reader.stop()
    cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()
    logger.info("RoadGuard AI stopped.")


if __name__ == "__main__":
    main()
