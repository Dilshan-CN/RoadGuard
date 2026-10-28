"""
tests/test_instant_crash.py

Unit tests for the instant-crash bypass path in AccidentDetector.

The instant-crash path fires on the FIRST frame (no persistence required) when:
  - Two vehicle tracks have IoU >= overlap_iou_threshold, AND
  - At least one vehicle has speed >= instant_crash_speed_threshold.

Tests
-----
test_high_speed_high_iou_instant_crash
    High speed + high IoU => 'instant_crash' fires on frame 1.

test_low_speed_high_iou_no_instant_crash
    Low speed + high IoU => instant-crash does NOT fire.

test_high_speed_low_iou_no_instant_crash
    High speed + low IoU => instant-crash does NOT fire.
"""

from __future__ import annotations

import pytest

from ai.accident_detector import AccidentDetector
from core.models import (
    BBox,
    MovementAnalysis,
    MovementSignal,
    TrackedObject,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _vehicle(
    tid: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    speed: float,
    class_name: str = "car",
) -> TrackedObject:
    obj = TrackedObject(track_id=tid, class_name=class_name, bbox=BBox(x1, y1, x2, y2))
    obj.speed_history = [speed] * 5
    
    # Generate center history to provide a sufficient relative velocity
    # We will simulate movement. For simplicity, we just make them move horizontally.
    # We give tid=1 positive velocity and tid=2 negative velocity
    vel = speed if tid == 1 else -speed
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    obj.center_history = [
        (cx - vel * 4, cy),
        (cx - vel * 3, cy),
        (cx - vel * 2, cy),
        (cx - vel, cy),
        (cx, cy)
    ]
    
    return obj


def _ma(tid: int, speed: float) -> MovementAnalysis:
    return MovementAnalysis(track_id=tid, signal=MovementSignal.NORMAL, speed=speed)


# ---------------------------------------------------------------------------
# Fixture: fresh detector for every test so persistence counters do not bleed
# ---------------------------------------------------------------------------

@pytest.fixture
def detector():
    return AccidentDetector()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_high_speed_high_iou_instant_crash(detector):
    """
    Two overlapping cars, at least one is fast.
    instant_crash must appear in the score breakdown on frame 1
    (no persistence requirement for the instant-crash path).
    Speed values are in px/s (fast_threshold = 20*30 = 600 px/s).
    """
    # These two bounding boxes overlap heavily - IoU will be well above 0.15.
    c1 = _vehicle(1, 0, 0, 100, 100, speed=900.0)   # fast (>600 px/s)
    c2 = _vehicle(2, 50, 0, 150, 100, speed=150.0)  # slow, but c1 is fast

    tracked = {1: c1, 2: c2}
    mvs = [
        MovementAnalysis(track_id=1, signal=MovementSignal.SUDDEN_STOP, speed=900.0),
        _ma(2, speed=150.0)
    ]

    # Run ONLY ONE frame - the instant-crash path must fire without persistence.
    score = detector.evaluate(tracked, mvs, fallen_ids=[])

    assert "instant_crash" in score.breakdown, (
        "Expected 'instant_crash' in breakdown on frame 1 with high IoU + high speed"
    )
    assert score.breakdown["instant_crash"] > 0
    assert 1 in score.contributing_ids
    assert 2 in score.contributing_ids


def test_low_speed_high_iou_no_instant_crash(detector):
    """
    Two overlapping cars, both below the speed threshold (600 px/s).
    The instant-crash bypass must NOT fire.
    """
    c1 = _vehicle(1, 0, 0, 100, 100, speed=150.0)   # slow (<600)
    c2 = _vehicle(2, 50, 0, 150, 100, speed=90.0)   # slow (<600)

    tracked = {1: c1, 2: c2}
    mvs = [_ma(1, speed=150.0), _ma(2, speed=90.0)]

    score = detector.evaluate(tracked, mvs, fallen_ids=[])

    assert "instant_crash" not in score.breakdown, (
        "instant_crash must NOT fire when both vehicles are slow, "
        "even if IoU is high"
    )


def test_high_speed_low_iou_no_instant_crash(detector):
    """
    One fast car, but the two vehicles do not overlap (IoU below threshold).
    The instant-crash bypass must NOT fire.
    """
    # Place vehicles far apart so IoU == 0.
    c1 = _vehicle(1, 0,   0,  80,  80, speed=1050.0)   # fast (>600)
    c2 = _vehicle(2, 300, 0, 380,  80, speed=1050.0)   # also fast, but separated

    tracked = {1: c1, 2: c2}
    mvs = [_ma(1, speed=1050.0), _ma(2, speed=1050.0)]

    score = detector.evaluate(tracked, mvs, fallen_ids=[])

    assert "instant_crash" not in score.breakdown, (
        "instant_crash must NOT fire when vehicles do not overlap, "
        "even if both are fast"
    )
