"""
tests/test_false_positive_overlap.py

Focused regression tests proving that normal multi-vehicle webcam scenes
(parked vehicles, slow traffic, close passes) do NOT create incidents.

Also confirms real collisions with supporting motion evidence ARE detected,
high-speed collision path is unbroken, and existing merged-box / short-
collision paths survive.

The fix: overlap and stationary_overlap are gated on impact evidence
(trajectory_changed_ids | speed_drop_ids | extreme_speed_ids) inside
CrashEventBuffer.composite_score.  Proximity alone is no longer sufficient.
"""

import math
import pytest

from core.config import reset_config
from core.models import (
    BBox,
    MovementAnalysis,
    MovementSignal,
    TrackedObject,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _car(tid, x1, y1, x2, y2, speed=5.0, history=None):
    obj = TrackedObject(track_id=tid, class_name="car", bbox=BBox(x1, y1, x2, y2))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if history is None:
        obj.center_history = [(cx, cy)] * 5
        obj.speed_history = [speed] * 5
    else:
        obj.center_history = history
        obj.speed_history = []
        for i in range(1, len(history)):
            p1, p2 = history[i - 1], history[i]
            obj.speed_history.append(math.hypot(p2[0] - p1[0], p2[1] - p1[1]) * 30.0)
    return obj


def _mv(tid, signal=MovementSignal.NORMAL, speed=5.0):
    return MovementAnalysis(track_id=tid, signal=signal, speed=speed)


def _run(detector, tracked, mvs, n=10):
    score = None
    for _ in range(n):
        score = detector.evaluate(tracked, mvs, [])
    return score


@pytest.fixture
def detector():
    reset_config()
    from ai.accident_detector import AccidentDetector
    return AccidentDetector()


# ===========================================================================
# Test 1: Two parked vehicles near each other -> NO incident
# ===========================================================================

def test_parked_vehicles_no_incident(detector):
    """Two stationary parked cars near each other must never trigger an incident.

    Before fix: stationary_overlap (45) + overlap (20) = 65 >= threshold (60).
    After fix: both signals gated on evidence_ids -> composite = 0.
    """
    car1 = _car(1, 0, 0, 100, 80, speed=0.0)
    car2 = _car(2, 40, 0, 140, 80, speed=0.0)
    tracked = {1: car1, 2: car2}
    mvs = [_mv(1, speed=0.0), _mv(2, speed=0.0)]

    score = _run(detector, tracked, mvs, n=20)
    assert score.total < detector.threshold, (
        f"Two parked cars must not create incident; got score={score.total} "
        f"breakdown={score.breakdown}"
    )


# ===========================================================================
# Test 2: Two slow vehicles near each other -> NO incident
# ===========================================================================

def test_slow_vehicles_no_incident(detector):
    """Slow-moving vehicles (e.g. traffic jam) side by side must not trigger."""
    car1 = _car(1, 0, 0, 100, 80, speed=8.0)
    car2 = _car(2, 40, 0, 140, 80, speed=8.0)
    tracked = {1: car1, 2: car2}
    mvs = [_mv(1, speed=8.0), _mv(2, speed=8.0)]

    score = _run(detector, tracked, mvs, n=20)
    assert score.total < detector.threshold, (
        f"Slow side-by-side traffic must not create incident; got {score.total}"
    )


# ===========================================================================
# Test 3: Boxes overlapping for many frames, normal motion -> NO incident
# ===========================================================================

def test_sustained_overlap_normal_motion_no_incident(detector):
    """Two cars that overlap for 30 frames with constant normal motion must not fire."""
    car1 = _car(1, 0, 0, 100, 80, speed=50.0)
    car2 = _car(2, 40, 0, 140, 80, speed=50.0)
    tracked = {1: car1, 2: car2}
    mvs = [_mv(1, speed=50.0), _mv(2, speed=50.0)]

    score = _run(detector, tracked, mvs, n=30)
    assert score.total < detector.threshold, (
        f"Sustained normal-motion overlap must not create incident; got {score.total}"
    )


# ===========================================================================
# Test 4: Proximity only (distance < 15 px, IoU ~ 0) -> NO incident
# ===========================================================================

def test_proximity_only_no_incident(detector):
    """Boxes almost touching (dist < 15 px, IoU ~ 0) without impact must not fire."""
    car1 = _car(1, 0, 0, 100, 80, speed=5.0)
    car2 = _car(2, 108, 0, 208, 80, speed=5.0)  # 8 px gap in x
    tracked = {1: car1, 2: car2}
    mvs = [_mv(1, speed=5.0), _mv(2, speed=5.0)]

    score = _run(detector, tracked, mvs, n=20)
    assert score.total < detector.threshold, (
        f"Proximity-only (no overlap) must not create incident; got {score.total}"
    )


# ===========================================================================
# Test 5: Close pass -> approach -> overlap -> separation -> NO incident
# ===========================================================================

def test_close_pass_no_incident(detector):
    """A close pass: cars overlap briefly then separate, no velocity change."""
    mvs_normal = [_mv(1, speed=100.0), _mv(2, speed=100.0)]

    # Approach (no overlap)
    for _ in range(5):
        tracked = {
            1: _car(1, 0, 0, 100, 80, speed=100.0),
            2: _car(2, 200, 0, 300, 80, speed=100.0),
        }
        detector.evaluate(tracked, mvs_normal, [])

    # Overlap (brief close pass)
    for _ in range(2):
        tracked = {
            1: _car(1, 80, 0, 180, 80, speed=100.0),
            2: _car(2, 120, 0, 220, 80, speed=100.0),
        }
        detector.evaluate(tracked, mvs_normal, [])

    # Separation
    score = None
    for _ in range(3):
        tracked = {
            1: _car(1, 200, 0, 300, 80, speed=100.0),
            2: _car(2, 0, 0, 100, 80, speed=100.0),
        }
        score = detector.evaluate(tracked, mvs_normal, [])

    assert score is not None
    assert score.total < detector.threshold, (
        f"Close pass must not create incident; got {score.total} breakdown={score.breakdown}"
    )


# ===========================================================================
# Test 6: Real collision with supporting motion evidence -> INCIDENT detected
# ===========================================================================

def test_real_collision_with_evidence_detected(detector):
    """A real collision: overlap + SUDDEN_STOP trajectory change -> INCIDENT fires."""
    car1 = _car(1, 0, 0, 100, 80, speed=25.0)
    car2 = _car(2, 40, 0, 140, 80, speed=5.0)
    tracked = {1: car1, 2: car2}
    mvs = [_mv(1, MovementSignal.SUDDEN_STOP, speed=2.0), _mv(2, speed=5.0)]

    score = _run(detector, tracked, mvs, n=10)
    assert score.total >= detector.threshold, (
        f"Real collision with SUDDEN_STOP evidence must detect; got {score.total}"
    )


# ===========================================================================
# Test 7: High-speed collision path still works
# ===========================================================================

def test_high_speed_collision_still_detected(detector):
    """Two fast vehicles with sudden stop -> incident fires above threshold."""
    FAST = 750.0  # px/s > instant_crash_speed (150 px/s)

    c1 = _car(1, 0, 0, 100, 80,
              history=[(0, 40), (25, 40), (50, 40), (75, 40), (100, 40)])
    c2 = _car(2, 60, 0, 160, 80,
              history=[(200, 40), (175, 40), (150, 40), (125, 40), (100, 40)])
    tracked = {1: c1, 2: c2}
    mvs = [_mv(1, MovementSignal.SUDDEN_STOP, FAST), _mv(2, FAST)]

    score = None
    for _ in range(2):
        score = detector.evaluate(tracked, mvs, [])

    assert score is not None
    assert score.total >= detector.threshold, (
        f"High-speed collision must still be detected; got {score.total}"
    )


# ===========================================================================
# Test 8: Merged-box behavior still works (not gated)
# ===========================================================================

def test_merged_box_not_gated(detector):
    """merged_box is NOT in the evidence-gated list -> passes composite unconditionally."""
    from core.models import IncidentScore

    frame_score = IncidentScore()
    frame_score.add("merged_box", 40.0)
    frame_score.contributing_ids.update({1, 2})

    buf = detector._buffer
    for _ in range(3):
        buf.add(frame_score, [], raw_traj_ids=set())

    composite = buf.composite_score(
        min_rel_speed=detector._min_relative_speed,
        score_collision=detector._score_collision,
    )
    assert "merged_box" in composite.breakdown, (
        "merged_box must pass through composite gate unfiltered"
    )
    assert composite.breakdown["merged_box"] == 40.0


# ===========================================================================
# Test 9: Short-collision speed-drop path still works
# ===========================================================================

def test_short_collision_speed_drop_still_works(detector):
    """A pair whose rel_speed drops >= 50% across the buffer window fires collision."""
    from ai.accident_detector import CrashEventBuffer
    from core.models import IncidentScore

    buf = CrashEventBuffer(
        window_size=6,
        score_combined_stop_overlap=25.0,
        extreme_rel_speed=375.0,
    )
    empty = IncidentScore()

    # High relative speed frame (approach/impact)
    buf.add(empty, [{"track_a": 1, "track_b": 2, "iou": 0.3,
                      "rel_speed": 400.0, "fast": True}])
    # Speed drops > 50% (deceleration after impact)
    buf.add(empty, [{"track_a": 1, "track_b": 2, "iou": 0.3,
                      "rel_speed": 50.0, "fast": False}])

    composite = buf.composite_score(min_rel_speed=60.0, score_collision=50.0)
    assert composite.breakdown.get("collision", 0.0) == pytest.approx(50.0), (
        "Short collision via speed-drop must still score"
    )


# ===========================================================================
# Test 10: overlap/stationary_overlap explicitly absent from composite
#           without evidence (direct assertion of gating correctness)
# ===========================================================================

def test_overlap_signals_absent_from_composite_without_evidence(detector):
    """overlap and stationary_overlap must not appear in composite without evidence."""
    car1 = _car(1, 0, 0, 100, 80, speed=0.0)
    car2 = _car(2, 40, 0, 140, 80, speed=0.0)
    tracked = {1: car1, 2: car2}
    mvs = [_mv(1, speed=0.0), _mv(2, speed=0.0)]

    score = _run(detector, tracked, mvs, n=20)
    assert "overlap" not in score.breakdown, (
        "overlap must not appear in composite without evidence"
    )
    assert "stationary_overlap" not in score.breakdown, (
        "stationary_overlap must not appear in composite without evidence"
    )
    assert score.total == 0.0


# ===========================================================================
# Test 11: low-speed 60% speed drop must NOT create speed-drop evidence
# ===========================================================================

def test_low_speed_drop_not_evidence(detector):
    """A drop from 10 px/s to 4 px/s (60%) must not trigger speed-drop evidence."""
    from ai.accident_detector import CrashEventBuffer
    from core.models import IncidentScore

    buf = CrashEventBuffer(
        window_size=6,
        score_combined_stop_overlap=25.0,
        extreme_rel_speed=375.0,
    )
    empty = IncidentScore()

    buf.add(empty, [{"track_a": 1, "track_b": 2, "iou": 0.3, "rel_speed": 10.0, "fast": False}])
    buf.add(empty, [{"track_a": 1, "track_b": 2, "iou": 0.3, "rel_speed": 4.0, "fast": False}])

    composite = buf.composite_score(min_rel_speed=60.0, score_collision=50.0)
    assert "collision" not in composite.breakdown, (
        "Low-speed drop should not trigger speed-drop evidence"
    )

# ===========================================================================
# Test 12: high starting relative speed with >=50% drop MUST create evidence
# ===========================================================================

def test_high_speed_drop_is_evidence(detector):
    """A drop from 100 px/s to 40 px/s (60%) must trigger speed-drop evidence."""
    from ai.accident_detector import CrashEventBuffer
    from core.models import IncidentScore

    buf = CrashEventBuffer(
        window_size=6,
        score_combined_stop_overlap=25.0,
        extreme_rel_speed=375.0,
    )
    empty = IncidentScore()

    buf.add(empty, [{"track_a": 1, "track_b": 2, "iou": 0.3, "rel_speed": 100.0, "fast": True}])
    buf.add(empty, [{"track_a": 1, "track_b": 2, "iou": 0.3, "rel_speed": 40.0, "fast": False}])

    composite = buf.composite_score(min_rel_speed=60.0, score_collision=50.0)
    assert composite.breakdown.get("collision", 0.0) == 50.0, (
        "High-speed drop must trigger speed-drop evidence"
    )

# ===========================================================================
# Test 13: instantaneous speed spike while avg_speed is low must NOT be fast
# ===========================================================================

def test_instantaneous_speed_spike_not_fast(detector):
    """If speed_history[-1] is high but avg_speed is low, 'fast' must be False."""
    car1 = _car(1, 0, 0, 100, 80, speed=10.0)
    car1.speed_history = [10.0, 10.0, 10.0, 10.0, 200.0]  # avg_speed = 48.0 < 150
    car2 = _car(2, 40, 0, 140, 80, speed=10.0)
    tracked = {1: car1, 2: car2}
    mvs = [_mv(1, speed=200.0), _mv(2, speed=10.0)]
    
    detector.evaluate(tracked, mvs, [])
    
    # Check the raw overlaps sent to the buffer
    raw_overlaps = detector._buffer.raw_overlaps[-1]
    assert len(raw_overlaps) == 1
    assert raw_overlaps[0]["fast"] is False, "Instantaneous spike should not be fast"


# ===========================================================================
# Test 14: genuinely high smoothed speed MUST be marked as fast
# ===========================================================================

def test_genuinely_high_speed_is_fast(detector):
    """If avg_speed is high, 'fast' must be True."""
    car1 = _car(1, 0, 0, 100, 80, speed=160.0)
    car1.speed_history = [160.0, 160.0, 160.0, 160.0, 160.0]  # avg_speed = 160.0 > 150
    car2 = _car(2, 40, 0, 140, 80, speed=10.0)
    tracked = {1: car1, 2: car2}
    mvs = [_mv(1, speed=160.0), _mv(2, speed=10.0)]
    
    detector.evaluate(tracked, mvs, [])
    
    raw_overlaps = detector._buffer.raw_overlaps[-1]
    assert len(raw_overlaps) == 1
    assert raw_overlaps[0]["fast"] is True, "Genuinely high speed should be fast"

