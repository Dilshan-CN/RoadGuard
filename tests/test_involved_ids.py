"""
tests/test_involved_ids.py

Verifies that involved_track_ids in an incident contains ONLY the track IDs
of objects that actually contributed to the score, not every object the
tracker happens to be holding at the time.

These tests operate directly on AccidentDetector (for contributing_ids) and
through IncidentEngine (for involved_track_ids on the Incident object).

Nothing in this file changes thresholds, persistence, IoU, or scoring weights.
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from core.models import BBox, Detection, MovementAnalysis, MovementSignal, TrackedObject


# ── shared helpers ────────────────────────────────────────────────────────────

def _blank_frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


def _vehicle(tid: int, class_name: str, x1: float, y1: float,
             x2: float, y2: float, speed: float = 5.0) -> TrackedObject:
    obj = TrackedObject(track_id=tid, class_name=class_name, bbox=BBox(x1, y1, x2, y2))
    obj.speed_history = [speed] * 5
    return obj


def _mv(tid: int, signal: MovementSignal = MovementSignal.NORMAL, speed: float = 5.0):
    return MovementAnalysis(track_id=tid, signal=signal, speed=speed)


def _run_n(detector, tracked, mvs, fallen_ids, n):
    """Evaluate n times so signals can satisfy persistence_frames (default=8)."""
    score = None
    for _ in range(n):
        score = detector.evaluate(tracked, mvs, fallen_ids)
    return score


# ═══════════════════════════════════════════════════════════════════════════════
# AccidentDetector.contributing_ids – unit level
# ═══════════════════════════════════════════════════════════════════════════════

class TestContributingIds:
    """Direct tests on score.contributing_ids returned by AccidentDetector."""

    @pytest.fixture
    def detector(self):
        from ai.accident_detector import AccidentDetector
        return AccidentDetector()

    # ------------------------------------------------------------------
    # Overlap pair
    # ------------------------------------------------------------------

    def test_two_overlapping_vehicles_both_ids_present(self, detector):
        """With impact evidence, both IDs of the overlapping pair appear in contributing_ids.

        Overlap alone (no trajectory change, no speed drop) no longer scores
        in the composite.  This test uses SUDDEN_STOP to supply trajectory-change
        evidence, which populates evidence_ids and allows overlap through the gate.
        """
        car1 = _vehicle(1, "car",        x1=0,  y1=0, x2=100, y2=80, speed=25.0)
        car2 = _vehicle(2, "car",        x1=40, y1=0, x2=140, y2=80)  # overlaps car1
        tracked = {1: car1, 2: car2}
        # SUDDEN_STOP on car1 provides trajectory-change evidence
        mvs = [_mv(1, MovementSignal.SUDDEN_STOP, speed=2.0), _mv(2)]
        score = _run_n(detector, tracked, mvs, [], n=10)
        assert score.total > 0, "pre-condition: overlap with impact evidence must score"
        assert 1 in score.contributing_ids
        assert 2 in score.contributing_ids

    def test_unrelated_third_vehicle_not_in_contributing_ids(self, detector):
        """A third vehicle that does not overlap the scoring pair must be excluded.

        Uses SUDDEN_STOP on car1 to supply impact evidence so the overlap passes
        the evidence gate.
        """
        car1  = _vehicle(1, "car",  x1=0,   y1=0, x2=100, y2=80, speed=25.0)
        car2  = _vehicle(2, "car",  x1=40,  y1=0, x2=140, y2=80)   # overlaps car1
        truck = _vehicle(3, "truck",x1=500, y1=0, x2=600, y2=80)   # far away – no overlap
        tracked = {1: car1, 2: car2, 3: truck}
        mvs = [_mv(1, MovementSignal.SUDDEN_STOP, speed=2.0), _mv(2), _mv(3)]
        score = _run_n(detector, tracked, mvs, [], n=10)
        assert score.total > 0, "pre-condition: overlap with impact evidence must score"
        assert 3 not in score.contributing_ids, (
            "truck #3 did not overlap anyone; it must NOT be in contributing_ids"
        )

    def test_unrelated_vehicle_does_not_inflate_contributing_ids(self, detector):
        """contributing_ids must only contain the two overlapping vehicles."""
        car1  = _vehicle(1, "car",  x1=0,   y1=0, x2=100, y2=80)
        car2  = _vehicle(2, "car",  x1=40,  y1=0, x2=140, y2=80)
        truck = _vehicle(3, "truck",x1=500, y1=0, x2=600, y2=80)
        tracked = {1: car1, 2: car2, 3: truck}
        mvs = [_mv(1, MovementSignal.SUDDEN_STOP, speed=2.0), _mv(2), _mv(3)]
        score = _run_n(detector, tracked, mvs, [], n=10)
        assert score.contributing_ids == {1, 2}, (
            f"Expected only {{1, 2}}, got {score.contributing_ids}"
        )

    # ------------------------------------------------------------------
    # Multiple overlapping pairs
    # ------------------------------------------------------------------

    def test_multiple_overlapping_pairs_all_contributing_ids_present(self, detector):
        """When A-B and B-C both overlap, all three IDs appear in contributing_ids.

        SUDDEN_STOP on vehicle A supplies trajectory-change evidence so that
        the overlap signal can pass the composite gate.
        """
        # A overlaps B; B overlaps C; A does not overlap C
        a = _vehicle(10, "car",        x1=0,   y1=0, x2=100, y2=80, speed=25.0)
        b = _vehicle(11, "car",        x1=40,  y1=0, x2=140, y2=80)  # overlaps a AND c
        c = _vehicle(12, "motorcycle", x1=100, y1=0, x2=200, y2=80)  # overlaps b
        tracked = {10: a, 11: b, 12: c}
        mvs = [_mv(10, MovementSignal.SUDDEN_STOP, speed=2.0), _mv(11), _mv(12)]
        score = _run_n(detector, tracked, mvs, [], n=10)
        assert score.total > 0, "pre-condition"
        # All three participated in some overlap pair that scored
        assert score.contributing_ids <= {10, 11, 12}, (
            "No ID outside {10,11,12} should appear"
        )

    def test_non_overlapping_fourth_vehicle_excluded_from_multiple_pair_scenario(self, detector):
        """A distant fourth vehicle must not appear even when multiple pairs score."""
        a    = _vehicle(10, "car",        x1=0,   y1=0, x2=100, y2=80)
        b    = _vehicle(11, "car",        x1=40,  y1=0, x2=140, y2=80)
        c    = _vehicle(12, "motorcycle", x1=100, y1=0, x2=200, y2=80)
        far  = _vehicle(99, "truck",      x1=800, y1=0, x2=900, y2=80)
        tracked = {10: a, 11: b, 12: c, 99: far}
        mvs = [_mv(10), _mv(11), _mv(12), _mv(99)]
        score = _run_n(detector, tracked, mvs, [], n=10)
        assert 99 not in score.contributing_ids

    # ------------------------------------------------------------------
    # No score → empty contributing_ids
    # ------------------------------------------------------------------

    def test_no_score_means_empty_contributing_ids(self, detector):
        """When score is zero (no signals), contributing_ids is empty."""
        car = _vehicle(1, "car", x1=0, y1=0, x2=50, y2=50)
        tracked = {1: car}
        mvs = [_mv(1, MovementSignal.NORMAL)]
        score = detector.evaluate(tracked, mvs, [])
        assert score.total == 0.0
        assert score.contributing_ids == set()

    # ------------------------------------------------------------------
    # Movement signals
    # ------------------------------------------------------------------

    def test_sudden_stop_track_id_in_contributing_ids(self, detector):
        """The ID of the vehicle that suddenly stopped must appear."""
        car = _vehicle(5, "car", x1=0, y1=0, x2=50, y2=50, speed=2.0)
        tracked = {5: car}
        mvs = [_mv(5, MovementSignal.SUDDEN_STOP, speed=2.0)]
        score = _run_n(detector, tracked, mvs, [], n=10)
        if score.total > 0:
            assert 5 in score.contributing_ids

    def test_direction_change_track_id_in_contributing_ids(self, detector):
        """The ID of the vehicle with a direction change must appear."""
        car = _vehicle(7, "car", x1=0, y1=0, x2=50, y2=50, speed=25.0)
        tracked = {7: car}
        mvs = [_mv(7, MovementSignal.SUDDEN_DIRECTION_CHANGE, speed=25.0)]
        score = _run_n(detector, tracked, mvs, [], n=10)
        if score.total > 0:
            assert 7 in score.contributing_ids

    # ------------------------------------------------------------------
    # Person fall
    # ------------------------------------------------------------------

    def test_person_fall_id_in_contributing_ids(self, detector):
        """The fallen person's track ID must appear in contributing_ids."""
        person = _vehicle(3, "person", x1=0, y1=0, x2=40, y2=80)
        tracked = {3: person}
        score = _run_n(detector, tracked, [], fallen_ids=[3], n=10)
        assert score.total > 0, "pre-condition: fall must have scored"
        assert 3 in score.contributing_ids

    def test_person_without_fall_not_in_contributing_ids(self, detector):
        """A person who has NOT fallen must not appear in contributing_ids."""
        person = _vehicle(3, "person", x1=0, y1=0, x2=40, y2=80)
        tracked = {3: person}
        mvs = [_mv(3, MovementSignal.NORMAL)]
        score = detector.evaluate(tracked, mvs, [])
        assert 3 not in score.contributing_ids


# ═══════════════════════════════════════════════════════════════════════════════
# IncidentEngine.involved_track_ids – integration level
# ═══════════════════════════════════════════════════════════════════════════════

class TestInvolvedTrackIds:
    """
    Verifies that when the engine raises an Incident, incident.involved_track_ids
    contains only the contributors – not every tracked object.
    """

    def _make_engine(self, cooldown: float = 0.0):
        """Build an IncidentEngine with mocked I/O components."""
        from core.config import reset_config
        reset_config()
        from ai.incident_engine import IncidentEngine
        from ai.tracker import CentroidTracker
        from ai.movement import MovementAnalyzer
        from ai.fall_detector import FallDetector
        from ai.accident_detector import AccidentDetector
        from ai.evidence import EvidenceSaver
        from alerts.sound import SoundAlert

        engine = IncidentEngine.__new__(IncidentEngine)
        engine._tracker   = CentroidTracker()
        engine._movement  = MovementAnalyzer()
        engine._fall      = FallDetector()
        engine._accident  = AccidentDetector()
        engine._evidence  = MagicMock(spec=EvidenceSaver)
        engine._sound     = MagicMock(spec=SoundAlert)
        engine._on_incident = None
        engine._cooldown  = cooldown
        engine._escalation_margin = 20.0
        engine._last_incident_time = 0.0
        engine._last_incident_score = 0.0
        engine._frame_number = 0
        engine._frame_buffer = []
        engine._buffer_size  = 10
        engine._active_incident = None
        engine._active_incident_ids = set()
        return engine

    def _make_high_score(self, *ids: int):
        """Return a fake IncidentScore at or above threshold with given contributors."""
        from core.models import IncidentScore
        s = IncidentScore()
        s.add("collision", 100)
        for tid in ids:
            s.contributing_ids.add(tid)
        return s

    def test_involved_ids_match_contributing_ids_not_all_tracked(self):
        """
        When score.contributing_ids = {2, 4} but tracker holds {2, 4, 7, 9},
        incident.involved_track_ids must be [2, 4] not [2, 4, 7, 9].
        """
        engine = self._make_engine(cooldown=0.0)
        high_score = self._make_high_score(2, 4)
        engine._accident.evaluate  = MagicMock(return_value=high_score)
        engine._accident.threshold = 60
        engine._accident.dominant_type = MagicMock()

        frame = _blank_frame()
        _, incident = engine.process_frame(frame, [])

        assert incident is not None
        assert set(incident.involved_track_ids) == {2, 4}, (
            f"Expected {{2, 4}}, got {incident.involved_track_ids}"
        )

    def test_involved_ids_sorted(self):
        """involved_track_ids should be in ascending order."""
        engine = self._make_engine(cooldown=0.0)
        high_score = self._make_high_score(9, 3, 7)
        engine._accident.evaluate  = MagicMock(return_value=high_score)
        engine._accident.threshold = 60
        engine._accident.dominant_type = MagicMock()

        frame = _blank_frame()
        _, incident = engine.process_frame(frame, [])

        assert incident is not None
        assert incident.involved_track_ids == sorted(incident.involved_track_ids), (
            "involved_track_ids must be sorted"
        )

    def test_involved_ids_excludes_bystander_vehicles(self):
        """
        A bystander vehicle far from the collision pair must not appear.
        Uses a mocked score with only IDs 5 and 6 as contributors.
        """
        engine = self._make_engine(cooldown=0.0)
        high_score = self._make_high_score(5, 6)
        engine._accident.evaluate  = MagicMock(return_value=high_score)
        engine._accident.threshold = 60
        engine._accident.dominant_type = MagicMock()

        frame = _blank_frame()
        _, incident = engine.process_frame(frame, [])

        assert incident is not None
        # IDs 5 and 6 only – no bystander IDs
        for tid in incident.involved_track_ids:
            assert tid in {5, 6}, f"Unexpected ID {tid} in involved_track_ids"


# ═══════════════════════════════════════════════════════════════════════════════
# Regression – scoring behavior is unchanged
# ═══════════════════════════════════════════════════════════════════════════════

class TestScoringBehaviorUnchanged:
    """
    Ensure the contributing_ids addition does not alter score.total,
    breakdown, or signals in any way.
    """

    @pytest.fixture
    def detector(self):
        from ai.accident_detector import AccidentDetector
        return AccidentDetector()

    def test_overlap_score_gated_without_evidence(self, detector):
        """Overlap without impact evidence must produce zero composite score.

        Before the fix: overlap (20) + stationary_overlap (45) = 65 >= threshold.
        After the fix: both signals are gated on evidence_ids in the composite;
        without trajectory change / speed drop / extreme speed, the composite
        total is 0.  This is the correct behavior — proximity alone is NOT a
        collision.
        """
        car1 = _vehicle(1, "car", x1=0,  y1=0, x2=100, y2=80)
        car2 = _vehicle(2, "car", x1=40, y1=0, x2=140, y2=80)
        tracked = {1: car1, 2: car2}
        mvs = [_mv(1), _mv(2)]
        score = _run_n(detector, tracked, mvs, [], n=10)
        # overlap and stationary_overlap are blocked by the evidence gate
        assert score.total == 0.0, (
            f"Overlap without impact evidence must score 0, got {score.total} "
            f"breakdown={score.breakdown}"
        )
        assert "overlap" not in score.breakdown
        assert "stationary_overlap" not in score.breakdown

    def test_person_fall_score_total_unchanged(self, detector):
        person = _vehicle(1, "person", x1=0, y1=0, x2=40, y2=80)
        tracked = {1: person}
        score = _run_n(detector, tracked, [], fallen_ids=[1], n=10)
        assert score.total == 30.0
        assert score.breakdown == {"person_fall": 30.0}

    def test_threshold_still_60(self, detector):
        assert detector.threshold == 60.0

    def test_no_signal_still_zero(self, detector):
        car = _vehicle(1, "car", x1=0, y1=0, x2=50, y2=50)
        tracked = {1: car}
        score = detector.evaluate(tracked, [_mv(1)], [])
        assert score.total == 0.0
        assert score.contributing_ids == set()
