"""
ai/evidence.py
Saves incident frames and metadata to disk.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from core.config import get_config
from core.logger import get_logger
from core.models import Incident

logger = get_logger(__name__)


class EvidenceSaver:
    def __init__(self):
        cfg = get_config()
        ev = cfg.evidence
        self._save_dir = Path(ev.get("save_dir", "recordings/incidents"))
        self._save_frame: bool = bool(ev.get("save_frame", True))
        self._save_metadata: bool = bool(ev.get("save_metadata", True))
        self._pre_incident_offset: int = int(ev.get("pre_incident_offset", 4))
        
        # max_saved: 0 means unlimited – recordings are NEVER auto-deleted.
        recordings_cfg = cfg.get("recordings", {})
        self._max_saved: int = int(recordings_cfg.get("max_saved", 0))
        self._unlimited: bool = self._max_saved == 0

    def _cleanup_old_recordings(self) -> None:
        """Remove oldest recordings when max_saved is exceeded.
        If max_saved is 0 (unlimited), this method does nothing.
        """
        if self._unlimited:
            # Unlimited storage – never delete recordings automatically.
            return

        if not self._save_dir.exists():
            return

        # Get all 6-digit directories
        recordings = []
        for p in self._save_dir.iterdir():
            if p.is_dir() and p.name.isdigit() and len(p.name) == 6:
                recordings.append(p)

        # Sort by numerical value
        recordings.sort(key=lambda p: int(p.name))

        import shutil
        while len(recordings) > self._max_saved:
            oldest = recordings.pop(0)
            shutil.rmtree(oldest)

    def save(
        self,
        incident: Incident,
        current_frame: np.ndarray,
        frame_buffer: Optional[List[np.ndarray]] = None,
    ) -> None:
        """Persist frame + metadata for incident to disk."""
        self._save_dir.mkdir(parents=True, exist_ok=True)
        recording_name = incident.incident_id
        
        incident_dir = self._save_dir / recording_name
        incident_dir.mkdir(parents=True, exist_ok=True)
        incident.evidence_dir = str(incident_dir)

        if self._save_frame:
            frame_to_save = current_frame
            if frame_buffer:
                # Go back by pre_incident_offset frames to capture the actual
                # impact moment rather than the aftermath.
                offset = min(self._pre_incident_offset, len(frame_buffer))
                frame_to_save = frame_buffer[-offset]

            frame_path = incident_dir / "incident_frame.jpg"
            try:
                cv2.imwrite(str(frame_path), frame_to_save)
                incident.frame_path = str(frame_path)
                logger.debug("Saved incident frame: %s", frame_path)
            except Exception as exc:
                logger.warning("Could not save frame: %s", exc)

        if self._save_metadata:
            meta = {
                "incident_id": incident.incident_id,
                "incident_type": incident.incident_type.value,
                "score": incident.score,
                "score_breakdown": incident.score_breakdown,
                "signals": incident.signals,
                "timestamp": incident.timestamp.isoformat(),
                "frame_number": incident.frame_number,
                "involved_track_ids": incident.involved_track_ids,
                "frame_path": incident.frame_path,
            }
            meta_path = incident_dir / "metadata.json"
            try:
                with open(meta_path, "w", encoding="utf-8") as fh:
                    json.dump(meta, fh, indent=2)
                incident.metadata_path = str(meta_path)
                logger.debug("Saved metadata: %s", meta_path)
            except Exception as exc:
                logger.warning("Could not save metadata: %s", exc)
                
        self._cleanup_old_recordings()
