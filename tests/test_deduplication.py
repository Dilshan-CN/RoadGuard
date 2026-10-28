"""
tests/test_deduplication.py

Focused tests for Fix 8: duplicate incident deduplication.
One physical accident must produce exactly ONE Incident ID.
"""

import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from core.config import reset_config
from core.models import IncidentScore, IncidentType


def _blank_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def _make_engine(cooldown: float = 30.0):
    """Build an IncidentEngine with mocked I/O and configurable cooldown."""
    reset_config()
    from ai.incident_engine import IncidentEngine
    from ai.tracker import CentroidTracker
    from ai.movement import MovementAnalyzer
    from ai.fall_detector import FallDetector
    from ai.accident_detector import AccidentDetector
    from ai.evidence import EvidenceSaver
    from alerts.sound import SoundAlert

    engine = IncidentEngine.__new__(IncidentEngine)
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


def _score(value: float, track_ids=(1, 2)):
    s = IncidentScore()
    s.add("collision", value)
    for tid in track_ids:
        s.contributing_ids.add(tid)
    return s


class TestDeduplication:
    """Fix 8: one physical accident → one Incident ID."""

    def test_one_accident_one_incident_id(self):
        """Three rapid bursts from the same track IDs must yield ONE Incident ID."""
        engine = _make_engine(cooldown=30.0)

        high = _score(100.0, track_ids=(1, 2))
        engine._accident.evaluate = MagicMock(return_value=high)
        engine._accident.threshold = 60
        engine._accident.dominant_type = MagicMock(return_value=IncidentType.COLLISION)

        frame = _blank_frame()

        _, inc1 = engine.process_frame(frame, [])
        assert inc1 is not None, "First frame should fire an incident"
        first_id = inc1.incident_id

        # Rapid second burst – same track IDs, within cooldown
        _, inc2 = engine.process_frame(frame, [])
        assert inc2 is not None, "Second burst should return an incident (reused)"
        assert inc2.incident_id == first_id, \
            f"Expected same Incident ID {first_id!r}, got {inc2.incident_id!r}"

        # Third burst
        _, inc3 = engine.process_frame(frame, [])
        assert inc3 is not None
        assert inc3.incident_id == first_id, \
            f"Third burst must reuse {first_id!r}, got {inc3.incident_id!r}"

    def test_repeated_signals_reuse_same_incident_id(self):
        """Ten consecutive frames with overlapping IDs → exactly one unique Incident ID."""
        engine = _make_engine(cooldown=30.0)

        high = _score(80.0, track_ids=(3, 4))
        engine._accident.evaluate = MagicMock(return_value=high)
        engine._accident.threshold = 60
        engine._accident.dominant_type = MagicMock(return_value=IncidentType.COLLISION)

        frame = _blank_frame()
        ids_seen = set()

        for _ in range(10):
            _, inc = engine.process_frame(frame, [])
            if inc is not None:
                ids_seen.add(inc.incident_id)

        assert len(ids_seen) == 1, \
            f"Expected exactly 1 unique Incident ID, found {len(ids_seen)}: {ids_seen}"

    def test_new_accident_after_cooldown_gets_new_id(self):
        """After cooldown expires, a new accident must get a fresh Incident ID."""
        engine = _make_engine(cooldown=0.05)   # very short for the test

        high = _score(100.0, track_ids=(1, 2))
        engine._accident.evaluate = MagicMock(return_value=high)
        engine._accident.threshold = 60
        engine._accident.dominant_type = MagicMock(return_value=IncidentType.COLLISION)

        frame = _blank_frame()

        _, inc1 = engine.process_frame(frame, [])
        assert inc1 is not None
        first_id = inc1.incident_id

        # Wait for cooldown to expire
        time.sleep(0.1)

        _, inc2 = engine.process_frame(frame, [])
        assert inc2 is not None, "A new incident after cooldown must fire"
        assert inc2.incident_id != first_id, \
            f"Expected a NEW Incident ID after cooldown, still got {inc2.incident_id!r}"

    def test_higher_score_updates_existing_incident(self):
        """A higher score within the same accident window updates the incident score
        but keeps the same Incident ID."""
        engine = _make_engine(cooldown=30.0)

        low = _score(70.0, track_ids=(5, 6))
        engine._accident.evaluate = MagicMock(return_value=low)
        engine._accident.threshold = 60
        engine._accident.dominant_type = MagicMock(return_value=IncidentType.COLLISION)

        frame = _blank_frame()
        _, inc1 = engine.process_frame(frame, [])
        assert inc1 is not None
        assert inc1.score == pytest.approx(70.0)
        first_id = inc1.incident_id

        # Higher score from same track IDs
        high = _score(130.0, track_ids=(5, 6))
        engine._accident.evaluate = MagicMock(return_value=high)

        _, inc2 = engine.process_frame(frame, [])
        assert inc2 is not None
        assert inc2.incident_id == first_id, "Score update must keep the same Incident ID"
        assert inc2.score == pytest.approx(130.0), "Score should be updated to the higher value"

    def test_different_track_ids_can_create_new_incident(self):
        """Completely different vehicles scoring within cooldown are a separate accident."""
        engine = _make_engine(cooldown=30.0)

        score_a = _score(100.0, track_ids=(1, 2))
        engine._accident.evaluate = MagicMock(return_value=score_a)
        engine._accident.threshold = 60
        engine._accident.dominant_type = MagicMock(return_value=IncidentType.COLLISION)

        frame = _blank_frame()
        _, inc1 = engine.process_frame(frame, [])
        assert inc1 is not None
        first_id = inc1.incident_id

        # Completely different track IDs – escalation score (>= last + 20)
        score_b = _score(150.0, track_ids=(7, 8))   # 150 >= 100 + 20 → escalation
        engine._accident.evaluate = MagicMock(return_value=score_b)

        _, inc2 = engine.process_frame(frame, [])
        assert inc2 is not None, "Different vehicles should still produce an incident via escalation"
        assert inc2.incident_id != first_id, \
            "Different track IDs must yield a NEW Incident ID"

    def test_incident_index_written_only_once_per_accident(self):
        """INCIDENT_IDS.txt must contain exactly one entry for a burst of same-ID signals."""
        import os
        engine = _make_engine(cooldown=30.0)

        high = _score(100.0, track_ids=(1, 2))
        engine._accident.evaluate = MagicMock(return_value=high)
        engine._accident.threshold = 60
        engine._accident.dominant_type = MagicMock(return_value=IncidentType.COLLISION)

        frame = _blank_frame()
        _, inc1 = engine.process_frame(frame, [])
        assert inc1 is not None
        first_id = inc1.incident_id

        # Three more bursts – same track IDs
        for _ in range(3):
            engine.process_frame(frame, [])

        index_file = os.path.join(
            os.environ.get("ROADGUARD_TEST_INCIDENTS_DIR", "recordings/incidents"),
            "INCIDENT_IDS.txt",
        )
        assert os.path.exists(index_file), "INCIDENT_IDS.txt should exist"

        with open(index_file) as f:
            content = f.read()

        # Count separator lines == number of written entries
        separator_count = content.count("-" * 40)
        assert separator_count == 1, \
            f"Expected 1 entry in INCIDENT_IDS.txt, found {separator_count}"
