"""
ai/incident_engine.py
Orchestrates the full AI pipeline per frame and decides whether to
raise an Incident.  Triggers evidence saving and alerts.
"""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, List, Optional

import numpy as np

from ai.accident_detector import AccidentDetector
from ai.evidence import EvidenceSaver
from ai.fall_detector import FallDetector
from ai.movement import MovementAnalyzer
from ai.tracker import CentroidTracker
from alerts.sound import SoundAlert
from core.config import get_config
from core.logger import get_logger
from core.models import Incident, IncidentStatus, IncidentScore, TrackedObject

logger = get_logger(__name__)

IncidentCallback = Callable[[Incident], None]


class IncidentEngine:
    """
    Full per-frame pipeline:
      detections → tracker → movement → fall → accident score → incident
    """

    def __init__(self, on_incident: Optional[IncidentCallback] = None):
        self._tracker = CentroidTracker()
        self._movement = MovementAnalyzer()
        self._fall = FallDetector()
        self._accident = AccidentDetector()
        self._evidence = EvidenceSaver()
        self._sound = SoundAlert()
        self._on_incident = on_incident

        cfg = get_config()
        self._cooldown: float = float(cfg.alerts.get("cooldown_seconds", 30))
        self._escalation_margin: float = float(cfg.alerts.get("cooldown_escalation_margin", 20.0))
        self._last_incident_time: float = 0.0
        self._last_incident_score: float = 0.0
        self._frame_number: int = 0

        # Frame buffer for pre-incident evidence
        self._frame_buffer: List[np.ndarray] = []
        self._buffer_size: int = int(cfg.evidence.get("frame_buffer_size", 30))

        # ── Deduplication state ──────────────────────────────────────────────
        # Holds the currently-open Incident and the set of track IDs that
        # caused it.  Reset when the cooldown window expires.
        self._active_incident: Optional[Incident] = None
        self._active_incident_ids: set = set()

    # ── helpers ─────────────────────────────────────────────────────────────

    def _ids_overlap(self, new_ids: set) -> bool:
        """Return True if *new_ids* share at least one track ID with the
        currently active incident.  An empty new_ids set is treated as
        no-overlap so it never falsely reuses an incident."""
        if not new_ids or not self._active_incident_ids:
            return False
        return bool(new_ids & self._active_incident_ids)

    def _write_incident_index(self, incident: Incident) -> None:
        """Append one block to INCIDENT_IDS.txt (called only for new incidents)."""
        test_dir = os.environ.get("ROADGUARD_TEST_INCIDENTS_DIR")
        if test_dir:
            os.makedirs(test_dir, exist_ok=True)
            index_file = os.path.join(test_dir, "INCIDENT_IDS.txt")
        else:
            index_file = "INCIDENT_IDS.txt"
            
        with open(index_file, "a") as f:
            f.write(f"Incident ID: {incident.incident_id}\n")
            f.write(f"Type: {incident.incident_type.value}\n")
            f.write(f"Score: {incident.score}\n")
            f.write(f"Time: {incident.timestamp.isoformat()}\n")
            f.write(f"Evidence: {incident.frame_path or 'None'}\n")
            f.write("-" * 40 + "\n")

    def process_frame(
        self,
        frame: np.ndarray,
        detections: list,
    ) -> tuple[Dict[int, TrackedObject], Optional[Incident]]:
        """
        Run one frame through the full pipeline.
        Returns (tracked_objects, incident_or_None).
        """
        self._frame_number += 1

        # Maintain frame buffer for evidence
        self._frame_buffer.append(frame.copy())
        if len(self._frame_buffer) > self._buffer_size:
            self._frame_buffer.pop(0)

        # ── 1. Track ────────────────────────────────────────────────────────
        tracked = self._tracker.update(detections)

        # ── 2. Movement analysis ────────────────────────────────────────────
        movement_analyses = self._movement.analyse(tracked)

        # ── 3. Fall detection ───────────────────────────────────────────────
        fallen_ids = self._fall.update(tracked)

        # ── 4. Accident score ───────────────────────────────────────────────
        score = self._accident.evaluate(tracked, movement_analyses, fallen_ids)

        # ── 5. Incident decision ─────────────────────────────────────────────
        incident: Optional[Incident] = None
        now = time.monotonic()

        if score.total >= self._accident.threshold:
            time_since = now - self._last_incident_time
            cooldown_passed = time_since >= self._cooldown
            is_escalation = (
                (not cooldown_passed)
                and (score.total >= self._last_incident_score + self._escalation_margin)
            )

            # Reset active incident when the cooldown window has fully elapsed
            if cooldown_passed and self._active_incident is not None:
                self._active_incident = None
                self._active_incident_ids = set()

            new_ids = set(score.contributing_ids)

            # ── Deduplication check ─────────────────────────────────────────
            # Within a cooldown window, if the new signal involves the same
            # track IDs as the open incident, reuse that incident (same ID,
            # no new INCIDENT_IDS.txt entry).  Update score if higher.
            if (
                not cooldown_passed
                and self._active_incident is not None
                and self._ids_overlap(new_ids)
            ):
                # Same physical accident – reuse existing incident
                if score.total > self._active_incident.score:
                    self._active_incident.score = score.total
                    self._active_incident.score_breakdown = score.breakdown
                    self._active_incident.signals = score.signals
                    self._last_incident_score = score.total
                    self._last_incident_time = now
                # Return the same incident object so callers see the update
                incident = self._active_incident

            elif cooldown_passed or is_escalation:
                # ── New incident ────────────────────────────────────────────
                self._last_incident_time = now
                self._last_incident_score = score.total
                incident_type = self._accident.dominant_type(score)
                # Only record the specific tracked objects whose signals
                # passed persistence and added to the score.
                involved = sorted(new_ids)

                incident = Incident(
                    incident_type=incident_type,
                    score=score.total,
                    score_breakdown=score.breakdown,
                    signals=score.signals,
                    frame_number=self._frame_number,
                    involved_track_ids=involved,
                )

                # Register as the active incident for deduplication
                self._active_incident = incident
                self._active_incident_ids = new_ids if new_ids else set(involved)

                # Save evidence
                self._evidence.save(incident, frame, self._frame_buffer)

                # Append to Incident ID index (only for genuinely new incidents)
                self._write_incident_index(incident)

                # Sound alert
                self._sound.beep()

                logger.warning(
                    "INCIDENT detected: id=%s type=%s score=%.1f",
                    incident.incident_id,
                    incident.incident_type.value,
                    incident.score,
                )

                if self._on_incident:
                    self._on_incident(incident)

        return tracked, incident

    @property
    def frame_number(self) -> int:
        return self._frame_number
