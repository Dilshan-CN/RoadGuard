"""
ai/fall_detector.py
Heuristic person-fall detector based on bounding-box aspect-ratio change.

When a standing person falls, their bounding box typically shifts from
portrait (height > width) to landscape (width > height).
This is a simple proxy signal; it is NOT a reliable fall detector
and must be combined with other signals before reporting an incident.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from core.logger import get_logger
from core.models import BBox, TrackedObject

logger = get_logger(__name__)

# Ratio thresholds
_STANDING_RATIO = 1.3   # height/width: person is probably standing
_FALLEN_RATIO = 0.8     # height/width: person is probably fallen / lying


class FallDetector:
    """Tracks aspect-ratio history per person track and flags potential falls."""

    def __init__(self, min_frames: int = 5, fallen_frames: int = 3):
        # min_frames: frames of standing before a fall can be detected
        self._min_frames = min_frames
        # fallen_frames: consecutive frames in fallen state to confirm
        self._fallen_frames = fallen_frames
        # track_id → deque of (ratio, is_standing)
        self._history: Dict[int, List[float]] = defaultdict(list)
        self._fallen_consecutive: Dict[int, int] = defaultdict(int)

    def update(self, tracked_objects: Dict[int, TrackedObject]) -> List[int]:
        """
        Update fall state for person objects.
        Returns list of track_ids where a fall is detected this frame.
        """
        fallen_ids: List[int] = []

        for tid, obj in tracked_objects.items():
            if obj.class_name != "person":
                continue

            bbox = obj.bbox
            if bbox.height < 10 or bbox.width < 10:
                continue  # too small, skip

            ratio = bbox.height / bbox.width
            hist = self._history[tid]
            hist.append(ratio)
            if len(hist) > 30:
                hist.pop(0)

            # Need enough history of standing
            standing_frames = sum(1 for r in hist if r >= _STANDING_RATIO)
            if standing_frames < self._min_frames:
                self._fallen_consecutive[tid] = 0
                logger.debug(
                    "FALL track_%d ratio=%.2f standing_frames=%d/%d [insufficient standing history]",
                    tid, ratio, standing_frames, self._min_frames,
                )
                continue

            # Current frame: fallen?
            if ratio <= _FALLEN_RATIO:
                self._fallen_consecutive[tid] += 1
            else:
                self._fallen_consecutive[tid] = 0

            if self._fallen_consecutive[tid] >= self._fallen_frames:
                fallen_ids.append(tid)
                logger.debug(
                    "FALL DETECTED: track_%d ratio=%.2f standing_frames=%d fallen_consec=%d [FIRED]",
                    tid, ratio, standing_frames, self._fallen_consecutive[tid],
                )
            else:
                logger.debug(
                    "FALL track_%d ratio=%.2f standing_frames=%d/%d "
                    "fallen_consec=%d/%d [not yet]",
                    tid, ratio,
                    standing_frames, self._min_frames,
                    self._fallen_consecutive[tid], self._fallen_frames,
                )

        # Clean up stale tracks
        active_ids = set(tracked_objects.keys())
        for tid in list(self._history.keys()):
            if tid not in active_ids:
                del self._history[tid]
                self._fallen_consecutive.pop(tid, None)

        return fallen_ids
