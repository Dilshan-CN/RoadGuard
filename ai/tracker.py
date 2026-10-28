"""
ai/tracker.py
Simple centroid-based tracker that assigns stable IDs to detections.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from typing import Dict, List, Tuple

import numpy as np

from core.config import get_config
from core.logger import get_logger
from core.models import BBox, Detection, TrackedObject

logger = get_logger(__name__)


class CentroidTracker:
    """
    Assigns integer track_ids by matching new detections to existing
    tracked objects via nearest-centroid distance.
    """

    def __init__(self):
        cfg = get_config()
        trk = cfg.tracking
        self.max_disappeared: int = int(trk.get("max_disappeared", 30))
        self.max_distance: float = float(trk.get("max_distance", 100))

        self._next_id: int = 0
        self._objects: Dict[int, TrackedObject] = OrderedDict()

    @property
    def objects(self) -> Dict[int, TrackedObject]:
        return self._objects

    def update(self, detections: List[Detection]) -> Dict[int, TrackedObject]:
        """Update tracker state with new detections; return current tracked objects."""
        # No detections – age all existing objects
        if not detections:
            ids_to_remove = []
            for tid in list(self._objects.keys()):
                self._objects[tid].disappeared += 1
                if self._objects[tid].disappeared > self.max_disappeared:
                    ids_to_remove.append(tid)
            for tid in ids_to_remove:
                logger.debug(
                    "TRACK REMOVED: track_%d class=%s (max_disappeared=%d reached)",
                    tid, self._objects[tid].class_name, self.max_disappeared,
                )
                del self._objects[tid]
            return self._objects

        new_centroids: List[Tuple[float, float]] = [d.bbox.center for d in detections]

        # If no tracked objects yet, register all detections
        if not self._objects:
            for i, det in enumerate(detections):
                self._register(det, new_centroids[i])
            return self._objects

        now_time = time.monotonic()
        existing_ids = list(self._objects.keys())
        
        # Predict the current centroid for each existing object based on its recent velocity
        existing_centroids = []
        for tid in existing_ids:
            obj = self._objects[tid]
            hist = obj.center_history
            if len(hist) >= 2 and obj.observation_time is not None and obj.speed_history:
                dt_now = max(0.001, min(2.0, now_time - obj.observation_time))
                dx = hist[-1][0] - hist[-2][0]
                dy = hist[-1][1] - hist[-2][1]
                dist_past = math.hypot(dx, dy)
                
                if dist_past > 1e-6:
                    dir_x = dx / dist_past
                    dir_y = dy / dist_past
                    speed_px_s = obj.speed_history[-1]
                    pred_cx = hist[-1][0] + (dir_x * speed_px_s * dt_now)
                    pred_cy = hist[-1][1] + (dir_y * speed_px_s * dt_now)
                    existing_centroids.append((pred_cx, pred_cy))
                else:
                    existing_centroids.append(hist[-1])
            else:
                existing_centroids.append(obj.bbox.center)

        # Build distance matrix
        D = np.zeros((len(existing_centroids), len(new_centroids)))
        for r, ec in enumerate(existing_centroids):
            for c, nc in enumerate(new_centroids):
                D[r, c] = math.hypot(ec[0] - nc[0], ec[1] - nc[1])

        # Greedy matching: sort by distance
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows: set = set()
        used_cols: set = set()

        for r, c in zip(rows, cols):
            if r in used_rows or c in used_cols:
                continue
            
            tid = existing_ids[r]
            obj = self._objects[tid]
            
            # Dynamic max distance based on object speed to maintain tracking during high-speed occlusion
            speed = obj.speed_history[-1] if obj.speed_history else 0.0
            # Allow jumping up to 0.5s of distance, but at least self.max_distance
            dynamic_max_dist = max(self.max_distance, speed * 0.5)
            
            if D[r, c] > dynamic_max_dist:
                continue
            prev_center = obj.bbox.center
            prev_time = obj.observation_time
            now = now_time
            obj.bbox = detections[c].bbox
            obj.class_name = detections[c].class_name
            obj.disappeared = 0
            obj.frame_count += 1
            obj.observation_time = now

            # Update center history
            obj.center_history.append(detections[c].bbox.center)
            if len(obj.center_history) > 60:
                obj.center_history.pop(0)

            # Compute speed in pixels-per-second, normalised by actual elapsed
            # time between observations.  This makes the value stable regardless
            # of inference FPS.
            #
            # Guard rules:
            #   - First observation (prev_time is None): speed = 0.0 so a newly
            #     registered track never generates a false high-speed reading.
            #   - dt < 1 ms (clock resolution / stall): clamp to 1 ms to avoid
            #     infinite speeds from timer artefacts.
            #   - dt > 2 s (very long stall): clamp so one slow frame does not
            #     produce an absurdly large speed that looks like a crash.
            MAX_DT = 2.0   # seconds
            MIN_DT = 0.001 # seconds
            if prev_time is None:
                speed = 0.0
            else:
                dt = max(MIN_DT, min(MAX_DT, now - prev_time))
                pixel_dist = math.hypot(
                    detections[c].bbox.center[0] - prev_center[0],
                    detections[c].bbox.center[1] - prev_center[1],
                )
                speed = pixel_dist / dt
            obj.speed_history.append(speed)
            if len(obj.speed_history) > 30:
                obj.speed_history.pop(0)

            # Assign track_id back to detection
            detections[c].track_id = tid

            used_rows.add(r)
            used_cols.add(c)

        # Unmatched existing → increment disappeared
        for r in range(len(existing_ids)):
            if r not in used_rows:
                tid = existing_ids[r]
                obj = self._objects[tid]
                obj.disappeared += 1
                # ── TELEMETRY: log why the track was unmatched ──────────────────
                best_dist = float(D[r].min()) if len(D[r]) > 0 else float("inf")
                logger.debug(
                    "TRACK UNMATCHED: track_%d class=%s "
                    "best_dist=%.1f max_distance=%d disappeared=%d/%d",
                    tid, obj.class_name,
                    best_dist, self.max_distance,
                    obj.disappeared, self.max_disappeared,
                )
                if obj.disappeared > self.max_disappeared:
                    logger.debug(
                        "TRACK REMOVED: track_%d class=%s (max_disappeared=%d reached)",
                        tid, obj.class_name, self.max_disappeared,
                    )
                    del self._objects[tid]

        # Unmatched new detections → register
        for c in range(len(detections)):
            if c not in used_cols:
                self._register(detections[c], new_centroids[c])

        return self._objects

    def _register(self, detection: Detection, centroid: Tuple[float, float]) -> int:
        tid = self._next_id
        self._next_id += 1
        obj = TrackedObject(
            track_id=tid,
            class_name=detection.class_name,
            bbox=detection.bbox,
            center_history=[centroid],
            observation_time=time.monotonic(),
        )
        self._objects[tid] = obj
        detection.track_id = tid
        logger.debug(
            "TRACK NEW: track_%d class=%s centroid=(%.0f, %.0f)",
            tid, detection.class_name, centroid[0], centroid[1],
        )
        return tid
