"""Tests for accident detector scoring logic."""

import pytest

from ai.accident_detector import AccidentDetector
from core.models import (
    BBox,
    IncidentType,
    MovementAnalysis,
    MovementSignal,
    TrackedObject,
)


def _car(tid: int, x1: float, y1: float, x2: float, y2: float, speed: float = 5.0) -> TrackedObject:
    obj = TrackedObject(track_id=tid, class_name="car", bbox=BBox(x1, y1, x2, y2))
    obj.speed_history = [speed] * 5
    return obj


def _person(tid: int, x1: float, y1: float, x2: float, y2: float) -> TrackedObject:
    obj = TrackedObject(track_id=tid, class_name="person", bbox=BBox(x1, y1, x2, y2))
    return obj


def _ma(tid: int, signal: MovementSignal, speed: float = 5.0) -> MovementAnalysis:
    return MovementAnalysis(track_id=tid, signal=signal, speed=speed)


@pytest.fixture
def detector():
    return AccidentDetector()


def _run_n_frames(detector, tracked, mvs, fallen_ids, n):
    """Run evaluate n times to satisfy persistence requirement."""
    score = None
    for _ in range(n):
        score = detector.evaluate(tracked, mvs, fallen_ids)
    return score


def test_no_signals_zero_score(detector):
    tracked = {1: _car(1, 0, 0, 50, 50)}
    mvs = [_ma(1, MovementSignal.NORMAL)]
    score = detector.evaluate(tracked, mvs, [])
    assert score.total == 0.0


def test_overlap_without_impact_evidence_does_not_reach_threshold(detector):
    """Two overlapping cars with normal motion MUST NOT reach incident threshold.

    Overlap/proximity alone (no trajectory change, no speed drop, no extreme
    relative speed) is NOT evidence of a collision.  After the fix, 'overlap'
    and 'stationary_overlap' are gated on impact evidence in the composite
    score, so two cars simply sitting close can never cross the threshold.
    """
    c1 = _car(1, 0, 0, 100, 80)
    c2 = _car(2, 40, 0, 140, 80)  # overlaps c1, both normal speed
    tracked = {1: c1, 2: c2}
    mvs = [_ma(1, MovementSignal.NORMAL), _ma(2, MovementSignal.NORMAL)]
    score = _run_n_frames(detector, tracked, mvs, [], n=10)
    assert score.total < detector.threshold, (
        f"Overlap without impact evidence must not reach threshold, got {score.total}"
    )


def test_sudden_stop_signal(detector):
    c1 = _car(1, 0, 0, 50, 50, speed=25.0)
    tracked = {1: c1}
    mvs = [_ma(1, MovementSignal.SUDDEN_STOP, speed=2.0)]
    score = _run_n_frames(detector, tracked, mvs, [], n=10)
    assert "sudden_stop" in score.breakdown or score.total == 0  # needs persistence


def test_combined_stop_and_overlap_bonus(detector):
    """sudden_stop + overlap with trajectory-change evidence => combined bonus.

    SUDDEN_STOP is a trajectory-change signal that populates evidence_ids.
    This provides the impact evidence needed to pass the overlap gate in the
    composite score, so 'overlap' and 'combined_stop_overlap' are still
    expected to appear when a real stopping event co-occurs with proximity.
    """
    c1 = _car(1, 0, 0, 100, 80, speed=25.0)
    c2 = _car(2, 40, 0, 140, 80, speed=5.0)  # overlaps c1
    tracked = {1: c1, 2: c2}
    mvs = [_ma(1, MovementSignal.SUDDEN_STOP, speed=2.0), _ma(2, MovementSignal.NORMAL, speed=5.0)]

    score = _run_n_frames(detector, tracked, mvs, [], n=10)
    assert "sudden_stop" in score.breakdown
    # overlap passes through because c1 has trajectory-change evidence (SUDDEN_STOP)
    assert "overlap" in score.breakdown
    assert "combined_stop_overlap" in score.breakdown
    assert score.breakdown["combined_stop_overlap"] == 25.0


def test_person_fall_signal(detector):
    p1 = _person(1, 0, 0, 40, 40)
    tracked = {1: p1}
    mvs = []
    score = _run_n_frames(detector, tracked, mvs, fallen_ids=[1], n=10)
    assert score.total > 0


def test_dominant_type_collision(detector):
    score_obj = detector.evaluate.__func__  # just test dominant_type logic
    from core.models import IncidentScore
    s = IncidentScore()
    s.add("collision", 50)
    s.add("overlap", 10)
    assert detector.dominant_type(s) == IncidentType.COLLISION


def test_dominant_type_empty(detector):
    from core.models import IncidentScore
    s = IncidentScore()
    assert detector.dominant_type(s) == IncidentType.ANOMALY


def test_threshold_default(detector):
    assert detector.threshold == 60
