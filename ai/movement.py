"""
ai/movement.py
Analyses per-object movement and returns MovementAnalysis signals.
Completely separate from incident scoring.
"""

from __future__ import annotations

import math
from typing import Dict, List

from core.config import get_config
from core.logger import get_logger
from core.models import MovementAnalysis, MovementSignal, TrackedObject

logger = get_logger(__name__)


def _angle_between(p1: tuple, p2: tuple, p3: tuple) -> float:
    """
    Angle (degrees) at p2 in the path p1→p2→p3.
    Returns 0 if segments are too short.
    """
    v1 = (p1[0] - p2[0], p1[1] - p2[1])
    v2 = (p3[0] - p2[0], p3[1] - p2[1])
    len1 = math.hypot(*v1)
    len2 = math.hypot(*v2)
    if len1 < 1e-6 or len2 < 1e-6:
        return 0.0
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    cos_a = max(-1.0, min(1.0, dot / (len1 * len2)))
    return math.degrees(math.acos(cos_a))


class MovementAnalyzer:
    """Analyses tracked objects and emits MovementSignal per object."""

    def __init__(self):
        cfg = get_config()
        mv = cfg.movement
        # fps_reference converts the human-readable px/frame threshold values
        # into px/s, matching the time-normalised speed now stored in
        # TrackedObject.speed_history.  Default of 30 preserves the original
        # behaviour when processing runs at roughly 30 FPS.
        fps_ref: float = float(mv.get("fps_reference", 30.0))
        self._stop_threshold: float = float(mv.get("sudden_stop_threshold", 15)) * fps_ref
        self._fast_threshold: float = float(mv.get("fast_speed_threshold", 20)) * fps_ref
        self._speed_window: int = int(mv.get("speed_window", 5))
        self._dir_change_threshold: float = float(mv.get("direction_change_threshold", 90))

    def analyse(self, tracked_objects: Dict[int, TrackedObject]) -> List[MovementAnalysis]:
        results: List[MovementAnalysis] = []
        for tid, obj in tracked_objects.items():
            analysis = self._analyse_object(obj)
            results.append(analysis)
        return results

    def _analyse_object(self, obj: TrackedObject) -> MovementAnalysis:
        speeds = obj.speed_history
        if not speeds:
            logger.debug(
                "MOVEMENT track_%d class=%s: no speed history -> STATIONARY",
                obj.track_id, obj.class_name,
            )
            return MovementAnalysis(
                track_id=obj.track_id,
                signal=MovementSignal.STATIONARY,
                speed=0.0,
            )

        current_speed = speeds[-1]
        window = speeds[-self._speed_window:] if len(speeds) >= self._speed_window else speeds
        avg_speed = sum(window) / len(window)

        # Direction change
        dir_change = 0.0
        history = obj.center_history
        if len(history) >= 3:
            dir_change = _angle_between(history[-3], history[-2], history[-1])

        # Classify
        if len(speeds) >= 5:
            # Use a window that sits before the last 2 frames so braking/slow
            # readings do not contaminate the "was fast" average.
            # We require at least 5 frames of history so we have a reliable "was fast" window
            # of at least 3 frames, preventing single-frame tracker jitters from scoring.
            prev_speeds = speeds[-5:-2]
            prev_avg = sum(prev_speeds) / 3
            # Require evidence that the vehicle was consistently moving, not just a 1-frame jitter.
            # At least 2 out of 3 prev_speeds must be > 5.0 (majority rule), tolerant of 1-frame occlusion dips.
            was_consistently_moving = sum(1 for s in prev_speeds if s > 5.0) >= 2
            was_fast = prev_avg >= self._fast_threshold and was_consistently_moving
            is_slow = current_speed < self._stop_threshold
            if was_fast and is_slow:
                logger.debug(
                    "MOVEMENT track_%d class=%s: SUDDEN_STOP "
                    "prev_avg=%.1f fast_thresh=%d current=%.1f stop_thresh=%d "
                    "history_len=%d",
                    obj.track_id, obj.class_name,
                    prev_avg, self._fast_threshold,
                    current_speed, self._stop_threshold,
                    len(speeds),
                )
                return MovementAnalysis(
                    track_id=obj.track_id,
                    signal=MovementSignal.SUDDEN_STOP,
                    speed=current_speed,
                    direction_change=dir_change,
                )

        # _angle_between returns ~180° for a straight path and small values for
        # sharp turns. A sudden direction change is a small interior angle, i.e.
        # the supplement (180 - dir_change) exceeds the configured threshold.
        if dir_change <= (180.0 - self._dir_change_threshold) and avg_speed >= self._fast_threshold:
            logger.debug(
                "MOVEMENT track_%d class=%s: SUDDEN_DIRECTION_CHANGE "
                "dir_change=%.1f avg_speed=%.1f history_len=%d",
                obj.track_id, obj.class_name, dir_change, avg_speed, len(speeds),
            )
            return MovementAnalysis(
                track_id=obj.track_id,
                signal=MovementSignal.SUDDEN_DIRECTION_CHANGE,
                speed=current_speed,
                direction_change=dir_change,
            )

        if current_speed >= self._fast_threshold:
            logger.debug(
                "MOVEMENT track_%d class=%s: HIGH_SPEED speed=%.1f history_len=%d",
                obj.track_id, obj.class_name, current_speed, len(speeds),
            )
            return MovementAnalysis(
                track_id=obj.track_id,
                signal=MovementSignal.HIGH_SPEED,
                speed=current_speed,
                direction_change=dir_change,
            )

        if current_speed < 2.0:
            logger.debug(
                "MOVEMENT track_%d class=%s: STATIONARY speed=%.1f history_len=%d",
                obj.track_id, obj.class_name, current_speed, len(speeds),
            )
            return MovementAnalysis(
                track_id=obj.track_id,
                signal=MovementSignal.STATIONARY,
                speed=current_speed,
                direction_change=dir_change,
            )

        logger.debug(
            "MOVEMENT track_%d class=%s: NORMAL speed=%.1f history_len=%d",
            obj.track_id, obj.class_name, current_speed, len(speeds),
        )
        return MovementAnalysis(
            track_id=obj.track_id,
            signal=MovementSignal.NORMAL,
            speed=current_speed,
            direction_change=dir_change,
        )
