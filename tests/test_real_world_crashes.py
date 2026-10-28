import pytest
from core.models import MovementSignal, IncidentScore
from ai.accident_detector import AccidentDetector
from tests.test_accident_detector import _car as _vehicle, _ma as _mv, _run_n_frames as _run_n

@pytest.fixture
def detector():
    return AccidentDetector()

def test_parked_vehicles_no_incident(detector):
    tracked = {1: _vehicle(1, 0, 0, 100, 100, speed=0.0), 2: _vehicle(2, 50, 0, 150, 100, speed=0.0)}
    mvs = [_mv(1, MovementSignal.STATIONARY, speed=0.0), _mv(2, MovementSignal.STATIONARY, speed=0.0)]
    score = _run_n(detector, tracked, mvs, [], n=10)
    assert score.total < 60

def test_close_pass_no_incident(detector):
    tracked = {1: _vehicle(1, 0, 0, 100, 100, speed=200), 2: _vehicle(2, 101, 0, 201, 100, speed=200)}
    mvs = [_mv(1, MovementSignal.NORMAL, speed=200), _mv(2, MovementSignal.NORMAL, speed=200)]
    score = _run_n(detector, tracked, mvs, [], n=10)
    assert score.total < 60

def test_braking_to_avoid_collision_no_incident(detector):
    tracked = {1: _vehicle(1, 0, 0, 100, 100, speed=200), 2: _vehicle(2, 101, 0, 201, 100, speed=10)}
    mvs = [_mv(1, MovementSignal.SUDDEN_STOP, speed=200), _mv(2, MovementSignal.NORMAL, speed=10)]
    score = _run_n(detector, tracked, mvs, [], n=10)
    assert score.total < 60

def test_lane_change_overlap_no_incident(detector):
    tracked = {1: _vehicle(1, 0, 0, 100, 100, speed=200), 2: _vehicle(2, 50, 0, 150, 100, speed=200)}
    mvs = [_mv(1, MovementSignal.NORMAL, speed=200), _mv(2, MovementSignal.NORMAL, speed=200)]
    score = _run_n(detector, tracked, mvs, [], n=10)
    assert score.total < 60

def test_rear_end_crash_incident(detector):
    tracked = {1: _vehicle(1, 0, 0, 100, 100, speed=100), 2: _vehicle(2, 50, 0, 150, 100, speed=10)}
    mvs = [_mv(1, MovementSignal.SUDDEN_STOP, speed=100), _mv(2, MovementSignal.NORMAL, speed=10)]
    score = _run_n(detector, tracked, mvs, [], n=10)
    assert score.total >= 60

def test_t_bone_incident(detector):
    tracked = {1: _vehicle(1, 0, 0, 100, 100, speed=100), 2: _vehicle(2, 50, 0, 150, 100, speed=100)}
    mvs = [_mv(1, MovementSignal.SUDDEN_DIRECTION_CHANGE, speed=100), _mv(2, MovementSignal.NORMAL, speed=100)]
    score = _run_n(detector, tracked, mvs, [], n=10)
    assert score.total >= 60

def test_side_swipe_incident(detector):
    tracked = {1: _vehicle(1, 0, 0, 100, 100, speed=100), 2: _vehicle(2, 50, 0, 150, 100, speed=100)}
    mvs = [_mv(1, MovementSignal.SUDDEN_DIRECTION_CHANGE, speed=100), _mv(2, MovementSignal.NORMAL, speed=100)]
    score = _run_n(detector, tracked, mvs, [], n=10)
    assert score.total >= 60

def test_low_speed_crash_incident(detector):
    tracked = {1: _vehicle(1, 0, 0, 100, 100, speed=30), 2: _vehicle(2, 50, 0, 150, 100, speed=10)}
    mvs = [_mv(1, MovementSignal.SUDDEN_STOP, speed=30), _mv(2, MovementSignal.NORMAL, speed=10)]
    score = _run_n(detector, tracked, mvs, [], n=10)
    assert score.total >= 60

def test_brief_collision_incident(detector):
    tracked = {1: _vehicle(1, 0, 0, 100, 100, speed=100), 2: _vehicle(2, 50, 0, 150, 100, speed=10)}
    mvs = [_mv(1, MovementSignal.SUDDEN_STOP, speed=100), _mv(2, MovementSignal.NORMAL, speed=10)]
    score = _run_n(detector, tracked, mvs, [], n=2) # brief
    assert score.total >= 60

def test_high_speed_collision_incident(detector):
    tracked = {1: _vehicle(1, 0, 0, 100, 100, speed=400), 2: _vehicle(2, 50, 0, 150, 100, speed=10)}
    mvs = [_mv(1, MovementSignal.SUDDEN_STOP, speed=400), _mv(2, MovementSignal.NORMAL, speed=10)]
    score = _run_n(detector, tracked, mvs, [], n=2)
    assert score.total >= 60
