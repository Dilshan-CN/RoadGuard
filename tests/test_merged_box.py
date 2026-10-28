"""
tests/test_merged_box.py

Fix 7 -- YOLO Merged-Box Collision Handling.

Four focused tests:
  1. Normal large vehicle box -> no collision signal.
  2. Suspicious merge + supporting motion -> collision evidence after persistence.
  3. Isolated box-size change (single vehicle, no disappearances) -> no collision.
  4. Repeated frames of the same merge -> no uncontrolled score accumulation.

All speed values are in px/s (fps_reference=30 scaling already applied in
AccidentDetector.__init__).
"""

from __future__ import annotations

import pytest

from ai.accident_detector import AccidentDetector
from core.config import reset_config
from core.models import BBox, MovementAnalysis, MovementSignal, TrackedObject


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _car(
    tid: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    speed: float = 0.0,
) -> TrackedObject:
    obj = TrackedObject(track_id=tid, class_name="car", bbox=BBox(x1, y1, x2, y2))
    obj.speed_history = [speed] * 5
    cx, cy = obj.bbox.center
    obj.center_history = [(cx, cy)] * 5
    return obj


def _mv(tid: int, speed: float = 0.0) -> MovementAnalysis:
    return MovementAnalysis(track_id=tid, signal=MovementSignal.NORMAL, speed=speed)


@pytest.fixture
def detector():
    reset_config()
    return AccidentDetector()


# ---------------------------------------------------------------------------
# Test 1 -- Normal large vehicle box -> no merged_box signal
# ---------------------------------------------------------------------------

def test_normal_large_vehicle_no_collision_signal(detector):
    """
    A large bus that has always been present should never trigger merged_box,
    even if its bounding box is very large.  No vehicles disappeared -- the
    'disappeared >= 2' condition cannot be met.
    """
    bus = _car(10, 0, 0, 400, 300, speed=50.0)
    tracked = {10: bus}
    mvs = [_mv(10, speed=50.0)]

    score = None
    for _ in range(10):
        score = detector.evaluate(tracked, mvs, [])

    assert "merged_box" not in score.breakdown, (
        "A single large bus that was always present must NOT trigger merged_box"
    )
    assert score.total < detector.threshold, (
        f"Score {score.total} must be below threshold {detector.threshold}"
    )


# ---------------------------------------------------------------------------
# Test 2 -- Suspicious merge + supporting motion -> collision evidence
# ---------------------------------------------------------------------------

def test_suspicious_merge_with_motion_evidence_triggers_signal(detector):
    """
    Two cars collide and disappear; a new, larger box appears in their location.
    At least one disappeared car was fast (speed >= 200 px/s threshold).
    After _mb_persistence frames merged_box must appear in the breakdown.
    """
    # Frame 0: two cars, each 100x80 px (area=8 000 px^2 each; sum=16 000).
    c1 = _car(1, 0, 0, 100, 80, speed=500.0)   # fast
    c2 = _car(2, 80, 0, 180, 80, speed=100.0)  # slow
    detector.evaluate({1: c1, 2: c2}, [_mv(1, 500.0), _mv(2, 100.0)], [])

    # Subsequent frames: c1 & c2 gone; merged box (track 3) appears.
    # dis_area_sum = 16 000.
    # Merged box: BBox(10, 0, 170, 140) -> 160x140 = 22 400 px^2 -> ratio=1.4 (in [1.3, 4.0]).
    # Disappeared centroid: ((50+130)/2, 40) = (90, 40).
    # New centroid: ((10+170)/2, 70) = (90, 70) -> dist = 30 px (< 120 limit).
    merged = _car(3, 10, 0, 170, 140, speed=0.0)

    tracked_merged = {3: merged}
    mvs_merged = [_mv(3, speed=0.0)]

    score = None
    for _ in range(4):  # one extra frame beyond persistence=3
        score = detector.evaluate(tracked_merged, mvs_merged, [])

    assert "merged_box" in score.breakdown, (
        f"merged_box must appear after persistence frames; breakdown={score.breakdown}"
    )
    assert score.breakdown["merged_box"] > 0
    assert 1 in score.contributing_ids or 2 in score.contributing_ids, (
        "Disappeared vehicle track IDs must be in contributing_ids"
    )


# ---------------------------------------------------------------------------
# Test 3 -- Isolated box-size change, no disappearances -> no signal
# ---------------------------------------------------------------------------

def test_isolated_box_size_change_no_disappearance_no_signal(detector):
    """
    A single vehicle track grows in bbox area (e.g. zooming in) but no other
    vehicle tracks disappeared.  The 'disappeared >= 2' condition is not met,
    so merged_box must NOT fire.
    """
    small_car = _car(5, 50, 50, 150, 130, speed=300.0)
    detector.evaluate({5: small_car}, [_mv(5, 300.0)], [])

    # Same track ID, suddenly larger box.
    large_car = _car(5, 0, 0, 300, 250, speed=300.0)

    score = None
    for _ in range(5):
        score = detector.evaluate({5: large_car}, [_mv(5, 300.0)], [])

    assert "merged_box" not in score.breakdown, (
        "A single existing track that grew in size must NOT trigger merged_box"
    )


# ---------------------------------------------------------------------------
# Test 4 -- Repeated frames -> no uncontrolled score accumulation
# ---------------------------------------------------------------------------

def test_repeated_merged_frames_no_score_explosion(detector):
    """
    Even after 30 frames of a persistent merged-box condition, the composite
    breakdown for 'merged_box' must equal exactly the configured score (40 pts).
    The CrashEventBuffer uses max() per signal so it cannot keep accumulating.
    """
    c1 = _car(1, 0, 0, 100, 80, speed=500.0)
    c2 = _car(2, 80, 0, 180, 80, speed=100.0)
    detector.evaluate({1: c1, 2: c2}, [_mv(1, 500.0), _mv(2, 100.0)], [])

    merged = _car(3, 10, 0, 170, 140, speed=0.0)
    tracked_merged = {3: merged}
    mvs_merged = [_mv(3, speed=0.0)]

    score = None
    for _ in range(30):
        score = detector.evaluate(tracked_merged, mvs_merged, [])

    expected_max = 40.0  # matches scores.merged_box in config.yaml
    mb_score = score.breakdown.get("merged_box", 0.0)
    assert mb_score == pytest.approx(expected_max, rel=0.01), (
        f"merged_box score must not exceed {expected_max}, got {mb_score}"
    )
