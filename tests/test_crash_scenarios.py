"""
tests/test_crash_scenarios.py

Comprehensive tests for the multi-variate crash detection logic.
"""

import pytest
import numpy as np

from core.models import BBox, TrackedObject, MovementAnalysis, MovementSignal
from core.config import reset_config

def setup_module():
    reset_config()

def _obj(tid, x1, y1, x2, y2, history=None):
    obj = TrackedObject(track_id=tid, class_name="car", bbox=BBox(x1, y1, x2, y2))
    if history:
        obj.center_history = history
        # synthesize speed history
        obj.speed_history = []
        for i in range(1, len(history)):
            p1 = history[i-1]
            p2 = history[i]
            dist = np.hypot(p2[0]-p1[0], p2[1]-p1[1]) * 30.0
            obj.speed_history.append(dist)
    else:
        obj.center_history = [((x1+x2)/2, (y1+y2)/2)] * 5
        obj.speed_history = [0.0] * 5
    return obj

def _mv(tid, signal=MovementSignal.NORMAL, speed=0.0):
    return MovementAnalysis(track_id=tid, signal=signal, speed=speed)

class TestCrashScenarios:
    @pytest.fixture
    def detector(self):
        reset_config()
        from ai.accident_detector import AccidentDetector
        return AccidentDetector()

    def test_short_high_speed_collision(self, detector):
        # DETECT: Two cars hit head-on, overlap only lasts 2 frames, one is fast
        # Speed in px/s: fast_threshold = 20*30 = 600, min_rel_speed = 8*30 = 240
        car1 = _obj(1, 0, 0, 100, 100, [(-50,50), (0,50), (50,50)])
        car2 = _obj(2, 50, 0, 150, 100, [(150,50), (100,50), (50,50)])
        # Frame 1: overlap with high speed
        score1 = detector.evaluate({1: car1, 2: car2}, [_mv(1, signal=MovementSignal.SUDDEN_STOP, speed=1500), _mv(2, speed=1500)], [])
        assert score1.total >= 60

    def test_slow_traffic_overlap(self, detector):
        # NO DETECTION: Cars overlapping in traffic jam (speeds in px/s, both below 600)
        car1 = _obj(1, 0, 0, 100, 100, [(0,50), (5,50), (10,50)])
        car2 = _obj(2, 50, 0, 150, 100, [(50,50), (55,50), (60,50)])
        score1 = detector.evaluate({1: car1, 2: car2}, [_mv(1, speed=150), _mv(2, speed=150)], [])
        assert score1.total < 60

    def test_parked_vehicles_touching(self, detector):
        # NO DETECTION: Zero speed (in px/s)
        car1 = _obj(1, 0, 0, 100, 100)
        car2 = _obj(2, 50, 0, 150, 100)
        score1 = detector.evaluate({1: car1, 2: car2}, [_mv(1, speed=0), _mv(2, speed=0)], [])
        assert score1.total < 60

    def test_crawling_vehicle_sudden_stop(self, detector):
        # NO sudden stop incident for crawling vehicle
        car1 = _obj(1, 0, 0, 100, 100)
        car1.speed_history = [5.0, 5.0, 6.0, 5.0, 1.0] # Never fast
        from ai.movement import MovementAnalyzer
        analyzer = MovementAnalyzer()
        analyses = analyzer.analyse({1: car1})
        assert analyses[0].signal != MovementSignal.SUDDEN_STOP

    def test_single_frame_overlap_no_detection(self, detector):
        # NO detection: overlap is just 1 frame, no high speed (speed in px/s)
        car1 = _obj(1, 0, 0, 100, 100)
        car2 = _obj(2, 50, 0, 150, 100)
        score1 = detector.evaluate({1: car1, 2: car2}, [_mv(1, speed=150), _mv(2, speed=150)], [])
        assert score1.total < 60

    def test_multiple_normal_overlapping_vehicles(self, detector):
        # NO score explosion (speeds in px/s, all below 600)
        car1 = _obj(1, 0, 0, 100, 100)
        car2 = _obj(2, 50, 0, 150, 100)
        car3 = _obj(3, 100, 0, 200, 100)
        car4 = _obj(4, 150, 0, 250, 100)
        score = detector.evaluate(
            {1: car1, 2: car2, 3: car3, 4: car4},
            [_mv(1, speed=150), _mv(2, speed=150), _mv(3, speed=150), _mv(4, speed=150)],
            []
        )
        assert score.total < 60
