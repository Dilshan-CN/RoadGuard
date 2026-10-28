"""
Shared data-models (pure Python dataclasses / dicts).
No database ORM here – kept simple for hackathon speed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# ── road-vehicle classification ──────────────────────────────────────────────
# Classes that participate in road-collision detection.
# Non-road transportation (airplane, train, boat) are intentionally excluded.
ROAD_VEHICLE_CLASSES: frozenset[str] = frozenset({
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
})


def is_road_vehicle(class_name: str) -> bool:
    """Return True only for vehicle types that operate on roads.

    airplane, train and boat are excluded so they never contribute to
    road-collision scoring.
    """
    return class_name in ROAD_VEHICLE_CLASSES


# ── bounding box ────────────────────────────────────────────────────────────

@dataclass
class BBox:
    """Axis-aligned bounding box in pixel coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def iou(self, other: "BBox") -> float:
        """Intersection-over-Union with another BBox."""
        inter_x1 = max(self.x1, other.x1)
        inter_y1 = max(self.y1, other.y1)
        inter_x2 = min(self.x2, other.x2)
        inter_y2 = min(self.y2, other.y2)
        inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
        union_area = self.area + other.area - inter_area
        return inter_area / union_area if union_area > 0 else 0.0

    def to_dict(self) -> Dict[str, float]:
        return {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}


# ── detection ───────────────────────────────────────────────────────────────

@dataclass
class Detection:
    """Single YOLO detection in one frame."""
    class_id: int
    class_name: str
    confidence: float
    bbox: BBox
    track_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 3),
            "bbox": self.bbox.to_dict(),
            "track_id": self.track_id,
        }


# ── tracked object ──────────────────────────────────────────────────────────

@dataclass
class TrackedObject:
    """State for a single tracked object across frames."""
    track_id: int
    class_name: str
    bbox: BBox
    # Speed / direction history
    speed_history: List[float] = field(default_factory=list)
    direction_history: List[float] = field(default_factory=list)
    center_history: List[Tuple[float, float]] = field(default_factory=list)
    disappeared: int = 0
    frame_count: int = 0
    # Monotonic timestamp of the most recent observation (seconds).
    # Set by CentroidTracker on every update so speed can be normalised
    # by actual elapsed time rather than per-processed-frame.
    observation_time: Optional[float] = None

    @property
    def current_speed(self) -> float:
        return self.speed_history[-1] if self.speed_history else 0.0

    @property
    def avg_speed(self) -> float:
        if not self.speed_history:
            return 0.0
        return sum(self.speed_history) / len(self.speed_history)


# ── movement signals ─────────────────────────────────────────────────────────

class MovementSignal(str, Enum):
    SUDDEN_STOP = "sudden_stop"
    SUDDEN_DIRECTION_CHANGE = "sudden_direction_change"
    HIGH_SPEED = "high_speed"
    STATIONARY = "stationary"
    NORMAL = "normal"


@dataclass
class MovementAnalysis:
    track_id: int
    signal: MovementSignal
    speed: float
    direction_change: float = 0.0


# ── incident ────────────────────────────────────────────────────────────────

class IncidentType(str, Enum):
    COLLISION = "collision"
    SUDDEN_STOP = "sudden_stop"
    OVERLAP = "overlap"
    PERSON_FALL = "person_fall"
    DIRECTION_CHANGE = "direction_change"
    ANOMALY = "anomaly"


class IncidentStatus(str, Enum):
    ACTIVE = "active"
    ACKNOWLEDGED = "acknowledged"


@dataclass
class IncidentScore:
    """Intermediate scoring object produced by the accident detector.

    contributing_ids: track IDs whose signals passed persistence and
    actually added points to this score.  Only those specific objects
    are recorded in the incident metadata – not every object the tracker
    happens to be holding at the time.
    """
    total: float = 0.0
    breakdown: Dict[str, float] = field(default_factory=dict)
    signals: List[str] = field(default_factory=list)
    contributing_ids: set = field(default_factory=set)

    def add(self, label: str, value: float) -> None:
        self.total += value
        self.breakdown[label] = self.breakdown.get(label, 0.0) + value
        if label not in self.signals:
            self.signals.append(label)

    def set_max(self, label: str, value: float) -> None:
        """Sets the score for a label to the maximum of its current value and the given value."""
        current = self.breakdown.get(label, 0.0)
        if value > current:
            self.total += (value - current)
            self.breakdown[label] = value
            if label not in self.signals:
                self.signals.append(label)


def generate_incident_id() -> str:
    # Allow tests to override the counter file location via env var so they
    # never pollute the production counter at the project root.
    counter_file = os.environ.get("ROADGUARD_INCIDENT_COUNTER", ".incident_counter")
    num = 1
    if os.path.exists(counter_file):
        try:
            with open(counter_file, "r") as f:
                content = f.read().strip()
                if content:
                    num = int(content) + 1
        except ValueError:
            pass

    with open(counter_file, "w") as f:
        f.write(str(num))
    return f"{num:06d}"

@dataclass
class Incident:
    """A confirmed incident record stored in memory / DB."""
    incident_id: str = field(default_factory=generate_incident_id)
    incident_type: IncidentType = IncidentType.ANOMALY
    score: float = 0.0
    score_breakdown: Dict[str, float] = field(default_factory=dict)
    signals: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    frame_number: int = 0
    evidence_dir: Optional[str] = None
    frame_path: Optional[str] = None
    metadata_path: Optional[str] = None
    involved_track_ids: List[int] = field(default_factory=list)
    status: IncidentStatus = IncidentStatus.ACTIVE
    acknowledged_at: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "incident_type": self.incident_type.value,
            "score": round(self.score, 1),
            "score_breakdown": self.score_breakdown,
            "signals": self.signals,
            "timestamp": self.timestamp.isoformat(),
            "frame_number": self.frame_number,
            "evidence_dir": self.evidence_dir,
            "frame_path": self.frame_path,
            "metadata_path": self.metadata_path,
            "involved_track_ids": self.involved_track_ids,
            "status": self.status.value,
            "acknowledged_at": self.acknowledged_at.isoformat() if self.acknowledged_at else None,
        }
