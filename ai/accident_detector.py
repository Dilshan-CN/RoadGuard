"""
ai/accident_detector.py

Heuristic accident / anomaly detector.
Converts raw movement signals + overlap checks into an IncidentScore.

IMPORTANT: A high score indicates *possible anomalous behaviour*.
It does NOT prove an accident occurred. This is a prototype.
No real emergency calls are made anywhere in this module.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from core.config import get_config
from core.logger import get_logger
from core.models import (
    BBox,
    IncidentScore,
    IncidentType,
    MovementAnalysis,
    MovementSignal,
    ROAD_VEHICLE_CLASSES,
    TrackedObject,
)

logger = get_logger(__name__)

_VEHICLE_CLASSES = ROAD_VEHICLE_CLASSES

def _pairs(items: list) -> list:
    """Return all unique pairs from a list."""
    result = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            result.append((items[i], items[j]))
    return result

def _get_velocity_pxs(obj: TrackedObject) -> Tuple[float, float]:
    """Return a velocity vector in px/s using the last two centre-history
    positions and the stored time-normalised speed.

    Falls back to raw pixel delta if speed_history is unavailable (unit tests
    that build TrackedObjects without going through the tracker).
    """
    history = obj.center_history
    if len(history) >= 2 and obj.speed_history:
        p1 = history[-2]
        p2 = history[-1]
        pixel_dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        speed_pxs = obj.speed_history[-1]  # already in px/s
        if pixel_dist > 1e-6:
            scale = speed_pxs / pixel_dist
            return ((p2[0] - p1[0]) * scale, (p2[1] - p1[1]) * scale)
        return (0.0, 0.0)
    if len(history) >= 2:
        p1, p2 = history[-2], history[-1]
        return (p2[0] - p1[0], p2[1] - p1[1])
    return (0.0, 0.0)

def _relative_speed(a: TrackedObject, b: TrackedObject) -> float:
    """Return relative speed in px/s between two tracked objects."""
    va = _get_velocity_pxs(a)
    vb = _get_velocity_pxs(b)
    return math.hypot(va[0] - vb[0], va[1] - vb[1])


class TemporalPairState:
    def __init__(self):
        self.state = "NORMAL"
        self.max_iou = 0.0
        self.max_rs = 0.0
        self.latest_rs = 0.0
        self.approach_speed_a = 0.0
        self.approach_speed_b = 0.0
        self.latest_speed_a = 0.0
        self.latest_speed_b = 0.0
        self.motion_change_signals = set()
        self.contact_duration = 0
        self.last_seen = 0
        self.fast = False

class TemporalCollisionEngine:
    """
    Maintains a temporal state machine for each pair of vehicles.
    Detects crashes by requiring both CONTACT and MOTION CHANGE.
    """
    def __init__(self, score_combined_stop_overlap: float = 25.0,
                 extreme_rel_speed: float = 375.0,
                 window_size: int = 6, window: Optional[int] = None):
        self.pairs: Dict[Tuple[int, int], TemporalPairState] = {}
        self.current_frame = 0
        self.score_combined_stop_overlap = score_combined_stop_overlap
        self._extreme_rel_speed = extreme_rel_speed
        
        self.window_size = window if window is not None else window_size
        self.events: List[IncidentScore] = []
        self.raw_overlaps: List[List[Dict]] = []

    def add(self, score: IncidentScore, raw_overlaps: List[Dict] = None, raw_traj_ids: set = None):
        if raw_overlaps is None:
            raw_overlaps = []
        if raw_traj_ids is None:
            raw_traj_ids = set()
            
        self.current_frame += 1
        self.events.append(score)
        if len(self.events) > self.window_size:
            self.events.pop(0)

        self.raw_overlaps.append(raw_overlaps)
        if len(self.raw_overlaps) > self.window_size:
            self.raw_overlaps.pop(0)
            
        for ro in raw_overlaps:
            pair = tuple(sorted([ro["track_a"], ro["track_b"]]))
            if pair not in self.pairs:
                self.pairs[pair] = TemporalPairState()
                
            p = self.pairs[pair]
            p.last_seen = self.current_frame
            
            iou = ro.get("iou", 0.0)
            dist = ro.get("dist", float('inf'))
            rs = ro.get("rel_speed", 0.0)
            speed_a = ro.get("speed_a", 0.0)
            speed_b = ro.get("speed_b", 0.0)
            fast = ro.get("fast", False)
            
            p.max_iou = max(p.max_iou, iou)
            p.max_rs = max(p.max_rs, rs)
            p.latest_rs = rs
            p.latest_speed_a = speed_a
            p.latest_speed_b = speed_b
            p.fast = p.fast or fast
            
            is_contact = iou > 0.0 or dist < 5.0
            is_approaching = rs > 5.0 and dist < 100.0
            
            if p.state == "NORMAL":
                if is_contact:
                    p.state = "CONTACT"
                    p.approach_speed_a = speed_a
                    p.approach_speed_b = speed_b
                elif is_approaching:
                    p.state = "APPROACH"
                    p.approach_speed_a = speed_a
                    p.approach_speed_b = speed_b
            elif p.state == "APPROACH":
                if is_contact:
                    p.state = "CONTACT"
                else:
                    p.approach_speed_a = max(p.approach_speed_a, speed_a)
                    p.approach_speed_b = max(p.approach_speed_b, speed_b)
            elif p.state == "CONTACT":
                p.contact_duration += 1
                if not is_contact:
                    p.state = "POST_IMPACT"
            elif p.state == "POST_IMPACT":
                if is_contact:
                    p.state = "CONTACT"
            
            if p.state in ("CONTACT", "POST_IMPACT"):
                if pair[0] in raw_traj_ids or pair[1] in raw_traj_ids:
                    p.motion_change_signals.add("traj_change")

        to_delete = [k for k, v in self.pairs.items() if self.current_frame - v.last_seen > 30]
        for k in to_delete:
            del self.pairs[k]

    def composite_score(self, min_rel_speed: float, score_collision: float) -> IncidentScore:
        composite = IncidentScore()
        
        for event in self.events:
            for signal, val in event.breakdown.items():
                if signal in ["person_fall", "sudden_expansion", "merged_box", "absorbed_box", "sudden_stop", "sudden_direction_change"]:
                    if val > composite.breakdown.get(signal, 0.0):
                        composite.breakdown[signal] = val
                        composite.contributing_ids.update(event.contributing_ids)
                        
        for pair, p in self.pairs.items():
            if self.current_frame - p.last_seen >= self.window_size:
                continue

            has_contact = p.max_iou > 0.0
            if not has_contact:
                continue
                
            has_traj_change = "traj_change" in p.motion_change_signals
            
            speed_drop_rs = (p.max_rs >= min_rel_speed) and (p.latest_rs <= p.max_rs * 0.5)
            speed_drop_a = (p.approach_speed_a >= 15.0) and (p.latest_speed_a < p.approach_speed_a * 0.5)
            speed_drop_b = (p.approach_speed_b >= 15.0) and (p.latest_speed_b < p.approach_speed_b * 0.5)
            speed_drop = speed_drop_rs or speed_drop_a or speed_drop_b
            
            extreme_hit = p.max_rs >= self._extreme_rel_speed
            
            has_motion_change = has_traj_change or speed_drop or extreme_hit
            
            if has_contact and has_motion_change:
                composite.contributing_ids.update(pair)
                
                if composite.breakdown.get("overlap", 0.0) < 20.0:
                    composite.breakdown["overlap"] = 20.0
                    
                if composite.breakdown.get("collision", 0.0) < score_collision:
                    composite.breakdown["collision"] = score_collision
                    
                if p.fast or extreme_hit:
                    if composite.breakdown.get("instant_crash", 0.0) < 75.0:
                        composite.breakdown["instant_crash"] = 75.0

        if "sudden_stop" in composite.breakdown and ("overlap" in composite.breakdown or "collision" in composite.breakdown):
            if "combined_stop_overlap" not in composite.breakdown:
                composite.breakdown["combined_stop_overlap"] = self.score_combined_stop_overlap
                
        composite.total = sum(composite.breakdown.values())
        composite.signals = list(composite.breakdown.keys())
        return composite


# Backward compatibility alias
CrashEventBuffer = TemporalCollisionEngine


class AccidentDetector:
    """
    Scores each frame for anomaly signals.
    Returns (IncidentScore, dominant_IncidentType) if score exceeds threshold.
    """

    def __init__(self):
        cfg = get_config()
        ad = cfg.accident_detection
        scores_cfg = ad.get("scores", {})
        self._overlap_threshold: float = float(ad.get("overlap_iou_threshold", 0.15))
        self._persistence: int = int(ad.get("persistence_frames", 8))
        self._threshold: float = float(ad.get("incident_threshold", 60))

        self._score_collision: float = float(scores_cfg.get("collision", 50))
        self._score_sudden_stop: float = float(scores_cfg.get("sudden_stop", 20))
        self._score_overlap: float = float(scores_cfg.get("overlap", 20))
        self._score_person_fall: float = float(scores_cfg.get("person_fall", 30))
        self._score_direction: float = float(scores_cfg.get("direction_change", 15))
        self._score_high_speed_overlap: float = float(scores_cfg.get("high_speed_overlap", 25))

        # Speed thresholds in config.yaml are expressed as px/frame at a
        # reference FPS (default 30).  They are scaled to px/s here so they
        # compare correctly against the time-normalised speeds now stored in
        # TrackedObject.speed_history.
        mv = cfg.movement
        fps_ref: float = float(mv.get("fps_reference", 30.0))
        self._instant_crash_speed: float = float(ad.get("instant_crash_speed_threshold", 20)) * fps_ref
        self._score_instant_crash: float = float(scores_cfg.get("instant_crash", 75))

        self._crash_event_window_frames: int = int(ad.get("crash_event_window_frames", 6))
        self._min_relative_speed: float = float(ad.get("min_relative_speed_for_overlap", 8.0)) * fps_ref
        self._instant_crash_max_score: float = float(ad.get("instant_crash_max_score", 75))

        # ── Merged-box heuristic config (Fix 7) ─────────────────────────────
        mb_cfg: Dict[str, Any] = ad.get("merged_box", {})
        self._mb_min_area_ratio: float = float(mb_cfg.get("min_area_ratio", 1.3))
        self._mb_max_area_ratio: float = float(mb_cfg.get("max_area_ratio", 4.0))
        self._mb_max_centroid_dist: float = float(mb_cfg.get("max_centroid_dist", 120.0))
        self._mb_min_speed: float = float(mb_cfg.get("min_disappeared_speed", 200.0))
        self._mb_persistence: int = int(mb_cfg.get("persistence_frames", 3))
        self._score_merged_box: float = float(scores_cfg.get("merged_box", 40))
        # Tracks per-frame vehicle state so disappearances can be detected.
        # Format: track_id -> {"area": float, "centroid": (cx, cy), "max_speed": float}
        self._prev_vehicle_states: Dict[int, Dict[str, Any]] = {}
        # Tracks currently classified as merged-box candidates.
        # Maps merged_track_id -> frozenset of disappeared track IDs.
        # Kept alive across frames so the persistence counter doesn't decay prematurely.
        self._active_merged_info: dict = {}  # {merged_tid: frozenset(disappeared_ids)}
        self._score_sudden_expansion: float = float(scores_cfg.get("sudden_expansion", 40))
        se_cfg: Dict[str, Any] = ad.get("sudden_expansion", {})
        self._se_area_ratio: float = float(se_cfg.get("area_ratio_threshold", 2.0))
        self._se_persistence: int = int(se_cfg.get("persistence_frames", 3))
        self._se_min_speed: float = float(se_cfg.get("min_speed", 100.0))
        self._score_combined_stop_overlap: float = float(scores_cfg.get("combined_stop_overlap", 25))
        self._score_stationary_overlap: float = float(scores_cfg.get("stationary_overlap", 45))
        self._stationary_speed: float = float(ad.get("stationary_speed_threshold", 10.0))
        self._extreme_rel_speed: float = self._instant_crash_speed * float(ad.get("extreme_rel_speed_factor", 2.5))
        self._score_absorbed_box: float = float(scores_cfg.get("absorbed_box", 40))

        self._persistence_counts: Dict[str, int] = {}
        self._buffer = TemporalCollisionEngine(
            self._score_combined_stop_overlap,
            self._extreme_rel_speed,
        )

    def evaluate(
        self,
        tracked_objects: Dict[int, TrackedObject],
        movement_analyses: List[MovementAnalysis],
        fallen_ids: List[int],
    ) -> IncidentScore:
        """
        Produce an IncidentScore for the current frame.
        Signals must persist across multiple frames before contributing to the score,
        except for high-confidence instant-crash signals.
        """
        frame_score = IncidentScore()
        mv_map: Dict[int, MovementAnalysis] = {m.track_id: m for m in movement_analyses}

        for mv in movement_analyses:
            if mv.signal == MovementSignal.SUDDEN_STOP:
                frame_score.set_max("sudden_stop", self._score_sudden_stop)
                frame_score.contributing_ids.add(mv.track_id)
            elif mv.signal == MovementSignal.SUDDEN_DIRECTION_CHANGE:
                frame_score.set_max("direction_change", self._score_direction)
                frame_score.contributing_ids.add(mv.track_id)
                
        for f_id in fallen_ids:
            frame_score.set_max("person_fall", self._score_person_fall)
            frame_score.contributing_ids.add(f_id)

        vehicle_objs = [o for o in tracked_objects.values() if o.class_name in _VEHICLE_CLASSES]
        person_objs = [o for o in tracked_objects.values() if o.class_name == "person"]

        # ── 0. Merged-box heuristic (Fix 7) ─────────────────────────────────
        # Detect when YOLO collapses two colliding vehicles into one large box.
        # Conditions (ALL must hold to avoid false positives):
        #   a) At least 2 vehicle tracks in prev frame are gone this frame.
        #   b) At least 1 new vehicle track appeared that was not in prev frame.
        #   c) New box area is within [min_area_ratio, max_area_ratio] x sum of
        #      disappeared areas.
        #   d) New box centroid is within max_centroid_dist of average centroid
        #      of disappeared vehicles.
        #   e) At least one disappeared vehicle had max_speed >= min_disappeared_speed.
        # Signal is gated by _mb_persistence frames (no single-frame trigger).
        current_signals: set = set()
        current_ids = {obj.track_id for obj in vehicle_objs}

        # Evict tracks no longer alive from the active-merged dict.
        for _gone_tid in [tid for tid in self._active_merged_info if tid not in current_ids]:
            del self._active_merged_info[_gone_tid]

        # For tracks already flagged as merged-box candidates, keep their key
        # alive in current_signals so the decay loop does not prune them.
        for _mb_tid, _mb_dis_ids in list(self._active_merged_info.items()):
            _mb_key = f"merged_box_{_mb_tid}"
            current_signals.add(_mb_key)
            self._persistence_counts[_mb_key] = (
                self._persistence_counts.get(_mb_key, 0) + 1
            )
            if self._persistence_counts[_mb_key] >= self._mb_persistence:
                frame_score.add("merged_box", self._score_merged_box)
                frame_score.contributing_ids.update(_mb_dis_ids)
                frame_score.contributing_ids.add(_mb_tid)
                logger.debug(
                    "MERGED-BOX SIGNAL persisted: track_%d count=%d",
                    _mb_tid, self._persistence_counts[_mb_key],
                )

        if self._prev_vehicle_states:
            prev_ids = set(self._prev_vehicle_states.keys())
            disappeared_ids = prev_ids - current_ids
            new_ids = current_ids - prev_ids

            # ── Absorbed-box heuristic: 1 vehicle disappears, a surviving
            # vehicle's bbox now encompasses the disappeared centroid and
            # grew significantly.  Handles YOLO merging one box into another
            # without creating a new track ID.
            if len(disappeared_ids) >= 1:
                surviving_ids = current_ids - new_ids  # tracks that existed before
                for dis_tid in disappeared_ids:
                    ds = self._prev_vehicle_states[dis_tid]
                    dis_cx, dis_cy = ds["centroid"]
                    for obj in vehicle_objs:
                        if obj.track_id not in surviving_ids:
                            continue
                        if obj.track_id not in self._prev_vehicle_states:
                            continue
                        prev_area = self._prev_vehicle_states[obj.track_id]["area"]
                        if prev_area <= 0:
                            continue
                        # Check: surviving bbox contains the disappeared centroid
                        # AND area grew by >= 30%
                        bbox = obj.bbox
                        contains = (bbox.x1 <= dis_cx <= bbox.x2 and
                                    bbox.y1 <= dis_cy <= bbox.y2)
                        area_grew = bbox.area / prev_area >= 1.3
                        if contains and area_grew:
                            ab_key = f"absorbed_{obj.track_id}_{dis_tid}"
                            current_signals.add(ab_key)
                            self._persistence_counts[ab_key] = (
                                self._persistence_counts.get(ab_key, 0) + 1
                            )
                            if self._persistence_counts[ab_key] >= self._mb_persistence:
                                frame_score.set_max("absorbed_box", self._score_absorbed_box)
                                frame_score.contributing_ids.add(obj.track_id)
                                frame_score.contributing_ids.add(dis_tid)
                                logger.debug(
                                    "ABSORBED-BOX: track_%d absorbed track_%d "
                                    "area_ratio=%.2f",
                                    obj.track_id, dis_tid,
                                    bbox.area / prev_area,
                                )

            if len(disappeared_ids) >= 2 and new_ids:
                dis_states = [self._prev_vehicle_states[tid] for tid in disappeared_ids]
                dis_area_sum = sum(s["area"] for s in dis_states)
                if dis_area_sum > 0:
                    dis_cx = sum(s["centroid"][0] for s in dis_states) / len(dis_states)
                    dis_cy = sum(s["centroid"][1] for s in dis_states) / len(dis_states)
                    max_dis_speed = max(s["max_speed"] for s in dis_states)

                    for obj in vehicle_objs:
                        if obj.track_id not in new_ids:
                            continue
                        if obj.track_id in self._active_merged_info:
                            continue  # already counted via the loop above
                        cand_area = obj.bbox.area
                        if cand_area <= 0:
                            continue
                        area_ratio = cand_area / dis_area_sum
                        cx, cy = obj.bbox.center
                        centroid_dist = math.hypot(cx - dis_cx, cy - dis_cy)

                        if (
                            self._mb_min_area_ratio <= area_ratio <= self._mb_max_area_ratio
                            and centroid_dist <= self._mb_max_centroid_dist
                            and max_dis_speed >= self._mb_min_speed
                        ):
                            mb_key = f"merged_box_{obj.track_id}"
                            current_signals.add(mb_key)
                            self._active_merged_info[obj.track_id] = frozenset(disappeared_ids)
                            self._persistence_counts[mb_key] = (
                                self._persistence_counts.get(mb_key, 0) + 1
                            )
                            if self._persistence_counts[mb_key] >= self._mb_persistence:
                                frame_score.add("merged_box", self._score_merged_box)
                                frame_score.contributing_ids.update(disappeared_ids)
                                frame_score.contributing_ids.add(obj.track_id)
                                logger.debug(
                                    "MERGED-BOX SIGNAL: track_%d area_ratio=%.2f "
                                    "centroid_dist=%.1f max_dis_speed=%.1f",
                                    obj.track_id, area_ratio, centroid_dist, max_dis_speed,
                                )
                            else:
                                logger.debug(
                                    "MERGED-BOX candidate: track_%d area_ratio=%.2f "
                                    "centroid_dist=%.1f count=%d/%d",
                                    obj.track_id, area_ratio, centroid_dist,
                                    self._persistence_counts[mb_key], self._mb_persistence,
                                )

        # ── Sudden Area Expansion (Invisible blur crash) ──────────────
        for obj in vehicle_objs:
            if obj.track_id in self._prev_vehicle_states:
                prev_state = self._prev_vehicle_states[obj.track_id]
                prev_area = prev_state["area"]
                obj_speed = max(obj.speed_history) if obj.speed_history else 0.0
                if prev_area > 0 and obj_speed >= self._se_min_speed:
                    area_ratio = obj.bbox.area / prev_area
                    if area_ratio > self._se_area_ratio:
                        exp_key = f"expansion_{obj.track_id}"
                        current_signals.add(exp_key)
                        self._persistence_counts[exp_key] = self._persistence_counts.get(exp_key, 0) + 1
                        if self._persistence_counts[exp_key] >= self._se_persistence:
                            frame_score.set_max("sudden_expansion", self._score_sudden_expansion)
                            frame_score.contributing_ids.add(obj.track_id)
                            logger.debug("SUDDEN EXPANSION: track_%d area_ratio=%.2f speed=%.1f", obj.track_id, area_ratio, obj_speed)

        frame_raw_overlaps = []

        for a, b in _pairs(vehicle_objs):
            iou = a.bbox.iou(b.bbox)
            
            # Compute shortest distance between bounding boxes
            dx = max(0.0, a.bbox.x1 - b.bbox.x2, b.bbox.x1 - a.bbox.x2)
            dy = max(0.0, a.bbox.y1 - b.bbox.y2, b.bbox.y1 - a.bbox.y2)
            dist = math.hypot(dx, dy)
            
            # We record raw overlaps if they are close or overlapping.
            if iou >= self._overlap_threshold or dist < 15.0:
                rel_speed = _relative_speed(a, b)
                
                speed_a = a.avg_speed
                speed_b = b.avg_speed
                fast = max(speed_a, speed_b) >= self._instant_crash_speed
                
                frame_raw_overlaps.append({
                    "track_a": a.track_id,
                    "track_b": b.track_id,
                    "iou": iou,
                    "dist": dist,
                    "rel_speed": rel_speed,
                    "speed_a": speed_a,
                    "speed_b": speed_b,
                    "fast": fast
                })

        for key in list(self._persistence_counts.keys()):
            if key not in current_signals:
                old = self._persistence_counts[key]
                self._persistence_counts[key] = max(0, old - 1)
                if self._persistence_counts[key] == 0:
                    del self._persistence_counts[key]

        # ── Update prev vehicle states for merged-box heuristic ──────────────
        self._prev_vehicle_states = {
            obj.track_id: {
                "area": obj.bbox.area,
                "centroid": obj.bbox.center,
                "max_speed": max(obj.speed_history) if obj.speed_history else 0.0,
            }
            for obj in vehicle_objs
        }

        # Add this frame's score to the temporal buffer
        raw_traj_ids = {ma.track_id for ma in movement_analyses if ma.signal in (MovementSignal.SUDDEN_STOP, MovementSignal.SUDDEN_DIRECTION_CHANGE)}
        self._buffer.add(frame_score, frame_raw_overlaps, raw_traj_ids)
        
        # The final score for the engine is the composite score over the window
        composite = self._buffer.composite_score(
            min_rel_speed=self._min_relative_speed,
            score_collision=self._score_collision
        )

        logger.debug(
            "Frame summary | active_signals=%s | persistence_counts=%s | "
            "frame_score=%.1f | composite_score=%.1f breakdown=%s",
            sorted(current_signals),
            dict(sorted(self._persistence_counts.items())),
            frame_score.total,
            composite.total,
            composite.breakdown,
        )

        return composite

    def _increment_persist(self, key: str, current_signals: set) -> None:
        self._persistence_counts[key] = self._persistence_counts.get(key, 0) + 1

    def _persist_ok(self, key: str) -> bool:
        return self._persistence_counts.get(key, 0) >= self._persistence

    @property
    def threshold(self) -> float:
        return self._threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        self._threshold = float(value)

    def dominant_type(self, score: IncidentScore) -> IncidentType:
        mapping = {
            "collision": IncidentType.COLLISION,
            "high_speed_overlap": IncidentType.COLLISION,
            "instant_crash": IncidentType.COLLISION,
            "merged_box": IncidentType.COLLISION,
            "overlap": IncidentType.OVERLAP,
            "sudden_stop": IncidentType.SUDDEN_STOP,
            "person_fall": IncidentType.PERSON_FALL,
            "direction_change": IncidentType.DIRECTION_CHANGE,
            "sudden_expansion": IncidentType.COLLISION,
            "combined_stop_overlap": IncidentType.COLLISION,
            "stationary_overlap": IncidentType.COLLISION,
            "absorbed_box": IncidentType.COLLISION,
        }
        if not score.breakdown:
            return IncidentType.ANOMALY
        top_key = max(score.breakdown, key=lambda k: score.breakdown[k])
        return mapping.get(top_key, IncidentType.ANOMALY)
