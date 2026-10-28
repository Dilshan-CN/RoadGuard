"""Tests for alert cooldown logic in the IncidentEngine."""

import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from core.models import BBox, Detection


def _blank_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def _car_detection(x1=10, y1=10, x2=100, y2=80, tid=None):
    d = Detection(
        class_id=2,
        class_name="car",
        confidence=0.9,
        bbox=BBox(x1, y1, x2, y2),
        track_id=tid,
    )
    return d


class TestCooldown:
    """
    Test that the engine respects cooldown between incidents.
    We mock EvidenceSaver and SoundAlert to avoid file I/O and sound.
    """

    def _make_engine(self, cooldown: float = 5.0):
        from core.config import reset_config
        reset_config()
        from ai.incident_engine import IncidentEngine
        engine = IncidentEngine.__new__(IncidentEngine)
        from ai.tracker import CentroidTracker
        from ai.movement import MovementAnalyzer
        from ai.fall_detector import FallDetector
        from ai.accident_detector import AccidentDetector
        from ai.evidence import EvidenceSaver
        from alerts.sound import SoundAlert

        engine._tracker = CentroidTracker()
        engine._movement = MovementAnalyzer()
        engine._fall = FallDetector()
        engine._accident = AccidentDetector()
        engine._evidence = MagicMock(spec=EvidenceSaver)
        engine._sound = MagicMock(spec=SoundAlert)
        engine._on_incident = None
        engine._cooldown = cooldown
        engine._escalation_margin = 20.0
        engine._last_incident_time = 0.0
        engine._last_incident_score = 0.0
        engine._frame_number = 0
        engine._frame_buffer = []
        engine._buffer_size = 10
        engine._active_incident = None
        engine._active_incident_ids = set()
        return engine

    def test_incident_fires_then_cooldown_blocks(self):
        engine = self._make_engine(cooldown=30.0)
        # Force last incident time to now
        engine._last_incident_time = time.monotonic()

        frame = _blank_frame()
        # Even with no detections, if cooldown is active no incident fires
        _, incident = engine.process_frame(frame, [])
        assert incident is None

    def test_cooldown_expires_allows_new_incident(self):
        engine = self._make_engine(cooldown=0.01)
        # Set last incident in the past
        engine._last_incident_time = time.monotonic() - 1.0

        # Mock the accident detector to always return above threshold
        from core.models import IncidentScore
        high_score = IncidentScore()
        high_score.add("collision", 100)
        engine._accident.evaluate = MagicMock(return_value=high_score)
        engine._accident.threshold = 60
        engine._accident.dominant_type = MagicMock()

        frame = _blank_frame()
        _, incident = engine.process_frame(frame, [])
        # With high score and expired cooldown, incident should fire
        assert incident is not None

    def test_cooldown_blocks_rapid_second_incident(self):
        engine = self._make_engine(cooldown=30.0)

        from core.models import IncidentScore
        high_score = IncidentScore()
        high_score.add("collision", 100)
        engine._accident.evaluate = MagicMock(return_value=high_score)
        engine._accident.threshold = 60
        engine._accident.dominant_type = MagicMock()

        frame = _blank_frame()

        # First call – should fire (cooldown not yet set)
        engine._last_incident_time = 0.0
        _, inc1 = engine.process_frame(frame, [])
        assert inc1 is not None

        # Second call immediately – cooldown blocks it
        _, inc2 = engine.process_frame(frame, [])
        assert inc2 is None

    def test_cooldown_escalation_bypasses_cooldown(self):
        engine = self._make_engine(cooldown=30.0)
        
        # Setup first incident
        engine._last_incident_time = time.monotonic()
        engine._last_incident_score = 65.0
        
        # Second incident comes in immediately but is much more severe (score 90)
        from core.models import IncidentScore
        high_score = IncidentScore()
        high_score.add("collision", 90.0)
        engine._accident.evaluate = MagicMock(return_value=high_score)
        engine._accident.threshold = 60
        engine._accident.dominant_type = MagicMock()
        
        frame = _blank_frame()
        _, inc = engine.process_frame(frame, [])
        
        # Should bypass cooldown (90 >= 65 + 20)
        assert inc is not None
        assert engine._last_incident_score == 90.0

    def test_cooldown_escalation_prevents_continuous_bypass(self):
        engine = self._make_engine(cooldown=30.0)
        
        # Setup first incident
        engine._last_incident_time = time.monotonic()
        engine._last_incident_score = 65.0
        
        # Second incident is severe (90) - this should bypass
        from core.models import IncidentScore
        severe_score = IncidentScore()
        severe_score.add("collision", 90.0)
        engine._accident.evaluate = MagicMock(return_value=severe_score)
        engine._accident.threshold = 60
        engine._accident.dominant_type = MagicMock()
        
        frame = _blank_frame()
        _, inc1 = engine.process_frame(frame, [])
        assert inc1 is not None  # Bypassed
        assert engine._last_incident_score == 90.0
        
        # Third incident is ALSO 90 (or 95), which is severe but NOT 20 points higher than the LAST one (90)
        similar_score = IncidentScore()
        similar_score.add("collision", 95.0)
        engine._accident.evaluate = MagicMock(return_value=similar_score)
        
        _, inc2 = engine.process_frame(frame, [])
        assert inc2 is None  # Blocked! (95 is not >= 90 + 20)
