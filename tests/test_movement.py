"""Tests for movement analysis."""

import pytest

from ai.movement import MovementAnalyzer, _angle_between
from core.models import BBox, MovementSignal, TrackedObject


def _make_obj(tid: int, speeds: list, centers: list = None, cls: str = "car") -> TrackedObject:
    obj = TrackedObject(
        track_id=tid,
        class_name=cls,
        bbox=BBox(0, 0, 50, 50),
    )
    obj.speed_history = speeds[:]
    if centers:
        obj.center_history = centers[:]
    else:
        # Build dummy linear history
        obj.center_history = [(i * 5.0, 0.0) for i in range(len(speeds) + 1)]
    return obj


@pytest.fixture
def analyzer():
    return MovementAnalyzer()


def test_stationary_object(analyzer):
    obj = _make_obj(1, [0.5, 0.3, 0.2])
    result = analyzer._analyse_object(obj)
    assert result.signal == MovementSignal.STATIONARY


def test_normal_movement(analyzer):
    # Speeds in px/s.  fast_threshold = 20 px/frame * 30 fps_ref = 600 px/s
    # These are below 600, above the 2.0 stationary threshold -> NORMAL
    obj = _make_obj(1, [150, 180, 210, 240, 210])
    result = analyzer._analyse_object(obj)
    assert result.signal == MovementSignal.NORMAL


def test_high_speed(analyzer):
    # 750–900 px/s >> 600 px/s threshold -> HIGH_SPEED
    obj = _make_obj(1, [750, 840, 900, 810])
    result = analyzer._analyse_object(obj)
    assert result.signal == MovementSignal.HIGH_SPEED


def test_sudden_stop(analyzer):
    # Was fast (>= 600 px/s), now slow (< 450 px/s = stop_threshold 15*30)
    obj = _make_obj(1, [750, 780, 810, 90, 60])
    result = analyzer._analyse_object(obj)
    assert result.signal == MovementSignal.SUDDEN_STOP


def test_sudden_stop_tolerates_occlusion_dip(analyzer):
    # Was fast, but had one frame of 0 speed due to tracker occlusion.
    # The last two frames are slow.
    # Speeds: [750, 0, 810, 90, 60]
    # prev_speeds = [750, 0, 810]. Average is 1560/3 = 520 > fast threshold? Wait.
    # The average needs to be >= 600 px/s (fast_threshold).
    # 750 + 0 + 1100 = 1850. 1850/3 = 616.
    obj = _make_obj(1, [750, 0, 1100, 90, 60])
    result = analyzer._analyse_object(obj)
    assert result.signal == MovementSignal.SUDDEN_STOP


def test_empty_history_returns_stationary(analyzer):
    obj = _make_obj(1, [])
    result = analyzer._analyse_object(obj)
    assert result.signal == MovementSignal.STATIONARY


def test_analyse_multiple_objects(analyzer):
    objs = {
        1: _make_obj(1, [750, 780, 810, 90]),  # was fast, now slow -> sudden_stop
        2: _make_obj(2, [0.5, 0.4]),            # stationary
        3: _make_obj(3, [240, 270, 240]),       # normal (below 600)
    }
    results = analyzer.analyse(objs)
    assert len(results) == 3
    by_id = {r.track_id: r for r in results}
    assert by_id[2].signal == MovementSignal.STATIONARY
    assert by_id[3].signal == MovementSignal.NORMAL


def test_angle_between_straight():
    """Straight line → ~180 degrees (going back same direction is ~0 after atan flip)."""
    angle = _angle_between((0, 0), (5, 0), (10, 0))
    # Going straight → angle at p2 between (0,0)→(5,0) and (5,0)→(10,0) is ~180°
    assert angle > 150


def test_angle_between_right_turn():
    angle = _angle_between((0, 0), (5, 0), (5, 5))
    assert 80 < angle < 100  # roughly 90°
