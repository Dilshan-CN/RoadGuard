"""
tests/test_short_collision.py

Tests for Fix 2: short (3–5 frame) collision detection via raw-overlap
buffering in CrashEventBuffer, without lowering the global persistence
threshold.
"""

import pytest
import math

from core.config import reset_config
from core.models import BBox, MovementAnalysis, MovementSignal, TrackedObject
from ai.accident_detector import AccidentDetector, TemporalCollisionEngine


# Speeds are in px/s.  Reference thresholds after fps_reference=30 scaling:
#   fast_threshold      = 20 * 30 = 600 px/s
#   stop_threshold      = 15 * 30 = 450 px/s
#   min_relative_speed  = 8  * 30 = 240 px/s
#   instant_crash_speed = 20 * 30 = 600 px/s
FAST_SPEED = 750.0    # px/s  (above 600)
SLOW_SPEED = 60.0     # px/s  (clearly below 600)
# ── helpers ────────────────────────────────────────────────────────────────


def _car(tid, x1, y1, x2, y2, speed=25.0, history=None):
    """Create a TrackedObject (car) with speed and center history."""
    obj = TrackedObject(track_id=tid, class_name="car", bbox=BBox(x1, y1, x2, y2))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if history is None:
        obj.center_history = [(cx, cy)] * 5
    else:
        obj.center_history = history
    # Synthesise speed from history if given
    if len(obj.center_history) >= 2:
        obj.speed_history = []
        for i in range(1, len(obj.center_history)):
            p1, p2 = obj.center_history[i - 1], obj.center_history[i]
            obj.speed_history.append(math.hypot(p2[0] - p1[0], p2[1] - p1[1]) * 30.0)
    else:
        obj.speed_history = [speed] * 5
    return obj


def _mv(tid, signal=MovementSignal.NORMAL, speed=25.0):
    return MovementAnalysis(track_id=tid, signal=signal, speed=speed)


# ── CrashEventBuffer unit tests ────────────────────────────────────────────

class TestCrashEventBufferRawOverlaps:

    def _buffer(self, window=6):
        return TemporalCollisionEngine(window_size=window)

    def _empty_score(self):
        from core.models import IncidentScore
        return IncidentScore()
        
    def _traj_score(self, tid: int):
        from core.models import IncidentScore
        score = IncidentScore()
        score.add("sudden_stop", 20.0)
        score.contributing_ids.add(tid)
        return score

    def test_overlap_with_relative_speed_scores_collision(self):
        """>=2 overlapping frames + sufficient relative speed => collision."""
        buf = self._buffer(window=6)
        # rel_speed in px/s: min_rel_speed threshold = 8*30 = 240 px/s
        raw = [{"track_a": 1, "track_b": 2, "iou": 0.3, "rel_speed": 300.0, "fast": True}]
        for _ in range(3):
            buf.add(self._traj_score(1), raw, raw_traj_ids={1})
        composite = buf.composite_score(min_rel_speed=240.0, score_collision=50.0)
        assert "collision" in composite.breakdown
        assert composite.breakdown["collision"] == pytest.approx(50.0)
        assert {1, 2}.issubset(composite.contributing_ids)

    def test_1_frame_overlap_does_not_score_collision(self):
        """Only 1 overlapping frame is not enough to trigger short collision."""
        buf = self._buffer(window=6)
        raw = [{"track_a": 1, "track_b": 2, "iou": 0.3, "rel_speed": 300.0, "fast": True}]
        buf.add(self._empty_score(), raw)
        composite = buf.composite_score(min_rel_speed=240.0, score_collision=50.0)
        assert composite.breakdown.get("collision", 0.0) == pytest.approx(0.0)

    def test_2_frame_overlap_scores_collision(self):
        """2 overlapping frames is now enough to trigger short collision."""
        buf = self._buffer(window=6)
        raw = [{"track_a": 1, "track_b": 2, "iou": 0.3, "rel_speed": 300.0, "fast": True}]
        for _ in range(2):
            buf.add(self._traj_score(1), raw, raw_traj_ids={1})
        composite = buf.composite_score(min_rel_speed=240.0, score_collision=50.0)
        assert composite.breakdown.get("collision", 0.0) == pytest.approx(50.0)

    def test_overlap_insufficient_rel_speed_no_collision(self):
        """>=2 frames of overlap but relative speed below threshold => no collision."""
        buf = self._buffer(window=6)
        # rel_speed of 90 px/s is well below 240 px/s min threshold
        raw = [{"track_a": 1, "track_b": 2, "iou": 0.3, "rel_speed": 90.0, "fast": False}]
        for _ in range(4):
            buf.add(self._empty_score(), raw)
        composite = buf.composite_score(min_rel_speed=240.0, score_collision=50.0)
        assert composite.breakdown.get("collision", 0.0) == pytest.approx(0.0)

    def test_overlap_slides_out_of_window(self):
        """After the overlap leaves the window, it should no longer score."""
        buf = self._buffer(window=4)
        raw = [{"track_a": 1, "track_b": 2, "iou": 0.3, "rel_speed": 300.0, "fast": True}]
        # Add 4 frames of overlap to fill the window and satisfy threshold
        for _ in range(4):
            buf.add(self._traj_score(1), raw, raw_traj_ids={1})
        assert buf.composite_score(min_rel_speed=240.0, score_collision=50.0).breakdown.get("collision", 0.0) > 0

        # Now add 4 more empty frames -- pushes old overlap out
        for _ in range(4):
            buf.add(self._empty_score(), [])
        composite = buf.composite_score(min_rel_speed=240.0, score_collision=50.0)
        assert composite.breakdown.get("collision", 0.0) == pytest.approx(0.0)

    def test_separate_pairs_tracked_independently(self):
        """A short collision between pair A-B should not implicate pair C-D."""
        buf = self._buffer(window=6)
        raw_ab = [{"track_a": 1, "track_b": 2, "iou": 0.3, "rel_speed": 360.0, "fast": True}]
        raw_cd = [{"track_a": 3, "track_b": 4, "iou": 0.2, "rel_speed": 90.0, "fast": False}]
        for _ in range(4):
            buf.add(self._traj_score(1), raw_ab + raw_cd, raw_traj_ids={1})
        composite = buf.composite_score(min_rel_speed=240.0, score_collision=50.0)
        # A-B triggered collision; C-D did not (low speed)
        assert "collision" in composite.breakdown
        assert 1 in composite.contributing_ids and 2 in composite.contributing_ids


# ── AccidentDetector integration tests ─────────────────────────────────────

class TestShortCollisionIntegration:

    @pytest.fixture
    def detector(self):
        reset_config()
        return AccidentDetector()

    def _overlapping_cars(self):
        """Two cars approaching head-on, overlapping bboxes."""
        c1 = _car(1, 0, 0, 100, 80,
                  history=[(0, 40), (25, 40), (50, 40), (75, 40), (100, 40)])
        c2 = _car(2, 60, 0, 160, 80,
                  history=[(200, 40), (175, 40), (150, 40), (125, 40), (100, 40)])
        return c1, c2

    def test_2_frame_overlap_high_rel_speed_triggers_incident(self, detector):
        """2 consecutive overlapping frames with high relative speed (px/s) => incident."""
        c1, c2 = self._overlapping_cars()
        tracked = {1: c1, 2: c2}
        mvs = [_mv(1, signal=MovementSignal.SUDDEN_STOP, speed=FAST_SPEED), _mv(2, speed=FAST_SPEED)]

        score = None
        for _ in range(2):
            score = detector.evaluate(tracked, mvs, [])

        assert score is not None
        assert score.total >= detector.threshold, (
            f"Expected short collision >= {detector.threshold}, got {score.total}"
        )

    def test_5_frame_overlap_high_rel_speed_triggers_incident(self, detector):
        """5-frame overlap with high speed (px/s) must also detect."""
        c1, c2 = self._overlapping_cars()
        tracked = {1: c1, 2: c2}
        mvs = [_mv(1, signal=MovementSignal.SUDDEN_STOP, speed=FAST_SPEED), _mv(2, speed=FAST_SPEED)]

        score = None
        for _ in range(5):
            score = detector.evaluate(tracked, mvs, [])

        assert score.total >= detector.threshold

    def test_brief_overlap_low_rel_speed_no_incident(self, detector):
        """Slow-moving cars overlapping for 4 frames (speed in px/s) should NOT trigger."""
        # Stationary cars, no relative motion
        c1 = _car(1, 0, 0, 100, 80, history=[(50, 40)] * 5)
        c2 = _car(2, 60, 0, 160, 80, history=[(110, 40)] * 5)
        tracked = {1: c1, 2: c2}
        mvs = [_mv(1, speed=SLOW_SPEED), _mv(2, speed=SLOW_SPEED)]

        score = None
        for _ in range(4):
            score = detector.evaluate(tracked, mvs, [])

        assert score.total < detector.threshold, (
            f"Static overlap should not trigger incident, got {score.total}"
        )

    def test_single_frame_overlap_buffer_count_is_one(self, detector):
        """After 1 frame, the buffer pair count must be 1 (not triggering buffer collision)."""
        c1, c2 = self._overlapping_cars()
        detector.evaluate({1: c1, 2: c2}, [_mv(1, speed=FAST_SPEED), _mv(2, speed=FAST_SPEED)], [])

        buf = detector._buffer
        pair_counts = {}
        for frame_overlaps in buf.raw_overlaps:
            for ro in frame_overlaps:
                pair = tuple(sorted([ro["track_a"], ro["track_b"]]))
                pair_counts[pair] = pair_counts.get(pair, 0) + 1
        max_count = max(pair_counts.values()) if pair_counts else 0
        assert max_count == 1

    def test_cars_separate_evidence_decays_from_window(self, detector):
        """After cars separate, short-collision evidence must decay out of the window."""
        c1, c2 = self._overlapping_cars()
        tracked_overlap = {1: c1, 2: c2}
        mvs_fast = [_mv(1, speed=25.0), _mv(2, speed=25.0)]

        # 3 frames of overlap
        for _ in range(3):
            detector.evaluate(tracked_overlap, mvs_fast, [])

        # Cars move apart — different track IDs, no overlap, no speed
        c3 = _car(10, 0, 0, 80, 80, history=[(40, 40)] * 5)
        c4 = _car(11, 200, 0, 280, 80, history=[(240, 40)] * 5)
        tracked_sep = {10: c3, 11: c4}
        mvs_sep = [_mv(10, speed=2.0), _mv(11, speed=2.0)]

        score_after = None
        for _ in range(10):
            score_after = detector.evaluate(tracked_sep, mvs_sep, [])

        assert score_after.total < detector.threshold, (
            f"Score should decay after separation, got {score_after.total}"
        )

    def test_instant_crash_still_fires_independently(self, detector):
        """Existing instant-crash bypass (frame 1) must remain unchanged by Fix 2."""
        # Two fast cars, high relative speed, overlapping
        c1 = _car(1, 0, 0, 100, 80,
                  history=[(0, 40), (50, 40)])    # 50 px movement -> speed 50
        c2 = _car(2, 60, 0, 160, 80,
                  history=[(200, 40), (150, 40)]) # moving in opposite direction
        tracked = {1: c1, 2: c2}
        mvs = [_mv(1, signal=MovementSignal.SUDDEN_STOP, speed=FAST_SPEED), _mv(2, speed=FAST_SPEED)]

        score = detector.evaluate(tracked, mvs, [])
        # instant_crash awards 75 pts on frame 1 -> above threshold 60
        assert score.total >= detector.threshold
        assert "instant_crash" in score.breakdown
