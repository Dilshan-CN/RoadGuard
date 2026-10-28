"""
tests/test_transportation.py

Tests for expanded transportation-vehicle detection in RoadGuard AI.

Covers:
  1. All 9 transportation class IDs are present in config.
  2. COCO class ID -> class_name mapping is correct (via _COCO_NAMES in detector).
  3. Road-vehicle classification (ROAD_VEHICLE_CLASSES / is_road_vehicle).
  4. airplane, train, boat are NOT road vehicles.
  5. person is supported (fall detection path).
  6. Existing accident-detection still works for road vehicles.
  7. Non-road transportation does NOT contribute to road-collision scoring.
"""

from __future__ import annotations

import pytest

# -- helpers ------------------------------------------------------------------


def _make_tracked(tid: int, class_name: str, x1=0, y1=0, x2=50, y2=50, speed=5.0):
    from core.models import BBox, TrackedObject
    obj = TrackedObject(track_id=tid, class_name=class_name, bbox=BBox(x1, y1, x2, y2))
    obj.speed_history = [speed] * 5
    return obj


def _run_n(detector, tracked, mvs, fallen_ids, n):
    score = None
    for _ in range(n):
        score = detector.evaluate(tracked, mvs, fallen_ids)
    return score


# =============================================================================
# TASK 1 - config: all 9 class IDs present
# =============================================================================

class TestConfigClassIds:
    """All 9 transportation COCO IDs must be listed in config.yaml."""

    EXPECTED_IDS = {0, 1, 2, 3, 4, 5, 6, 7, 8}
    EXPECTED_NAMES = {
        "person", "bicycle", "car", "motorcycle",
        "airplane", "bus", "train", "truck", "boat",
    }

    def test_class_ids_complete(self):
        from core.config import Config
        cfg = Config()
        ids = set(cfg.detection.get("class_ids", []))
        assert ids == self.EXPECTED_IDS, (
            f"config class_ids missing: {self.EXPECTED_IDS - ids}"
        )

    def test_target_classes_complete(self):
        from core.config import Config
        cfg = Config()
        names = set(cfg.detection.get("target_classes", []))
        assert names == self.EXPECTED_NAMES, (
            f"config target_classes missing: {self.EXPECTED_NAMES - names}"
        )

    def test_nine_class_ids_total(self):
        from core.config import Config
        cfg = Config()
        assert len(cfg.detection.get("class_ids", [])) == 9


# =============================================================================
# TASK 2 - detector: COCO ID -> class_name mapping
# =============================================================================

class TestCocoNameMapping:
    """_COCO_NAMES in detector must map all 9 transportation IDs correctly."""

    EXPECTED_MAP = {
        0: "person",
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        4: "airplane",
        5: "bus",
        6: "train",
        7: "truck",
        8: "boat",
    }

    def test_all_ids_map_correctly(self):
        from ai.detector import _COCO_NAMES
        for cls_id, expected_name in self.EXPECTED_MAP.items():
            assert cls_id < len(_COCO_NAMES), f"class_id {cls_id} out of range"
            assert _COCO_NAMES[cls_id] == expected_name, (
                f"ID {cls_id}: expected '{expected_name}', "
                f"got '{_COCO_NAMES[cls_id]}'"
            )

    def test_person_id_zero(self):
        from ai.detector import _COCO_NAMES
        assert _COCO_NAMES[0] == "person"

    def test_bicycle_id_one(self):
        from ai.detector import _COCO_NAMES
        assert _COCO_NAMES[1] == "bicycle"

    def test_airplane_id_four(self):
        from ai.detector import _COCO_NAMES
        assert _COCO_NAMES[4] == "airplane"

    def test_train_id_six(self):
        from ai.detector import _COCO_NAMES
        assert _COCO_NAMES[6] == "train"

    def test_boat_id_eight(self):
        from ai.detector import _COCO_NAMES
        assert _COCO_NAMES[8] == "boat"


# =============================================================================
# TASK 3 - road-vehicle classification
# =============================================================================

class TestRoadVehicleClassification:
    """ROAD_VEHICLE_CLASSES and is_road_vehicle() must classify correctly."""

    ROAD_VEHICLES = {"bicycle", "car", "motorcycle", "bus", "truck"}
    NON_ROAD = {"airplane", "train", "boat"}

    def test_road_vehicles_in_set(self):
        from core.models import ROAD_VEHICLE_CLASSES
        assert self.ROAD_VEHICLES <= set(ROAD_VEHICLE_CLASSES)

    def test_non_road_excluded_from_set(self):
        from core.models import ROAD_VEHICLE_CLASSES
        for name in self.NON_ROAD:
            assert name not in ROAD_VEHICLE_CLASSES, (
                f"'{name}' must NOT be in ROAD_VEHICLE_CLASSES"
            )

    def test_is_road_vehicle_true_for_road_vehicles(self):
        from core.models import is_road_vehicle
        for name in self.ROAD_VEHICLES:
            assert is_road_vehicle(name), f"is_road_vehicle('{name}') should be True"

    def test_is_road_vehicle_false_for_airplane(self):
        from core.models import is_road_vehicle
        assert not is_road_vehicle("airplane")

    def test_is_road_vehicle_false_for_train(self):
        from core.models import is_road_vehicle
        assert not is_road_vehicle("train")

    def test_is_road_vehicle_false_for_boat(self):
        from core.models import is_road_vehicle
        assert not is_road_vehicle("boat")

    def test_is_road_vehicle_false_for_person(self):
        """Person is NOT a road vehicle (uses fall-detection path instead)."""
        from core.models import is_road_vehicle
        assert not is_road_vehicle("person")

    def test_road_vehicle_set_has_five_entries(self):
        from core.models import ROAD_VEHICLE_CLASSES
        assert len(ROAD_VEHICLE_CLASSES) == 5

    def test_bicycle_is_road_vehicle(self):
        from core.models import is_road_vehicle
        assert is_road_vehicle("bicycle")


# =============================================================================
# TASK 4a - existing accident detection still works for road vehicles
# =============================================================================

class TestAccidentDetectionRoadVehicles:
    """Road-vehicle collisions must still trigger anomaly scores."""

    @pytest.fixture
    def detector(self):
        from ai.accident_detector import AccidentDetector
        return AccidentDetector()

    def test_bicycle_car_overlap_scores(self, detector):
        """bicycle + car overlap with impact evidence contributes to incident score."""
        from core.models import MovementSignal, MovementAnalysis
        bicycle = _make_tracked(1, "bicycle", x1=0, y1=0, x2=100, y2=80, speed=25.0)
        car = _make_tracked(2, "car", x1=40, y1=0, x2=140, y2=80)
        tracked = {1: bicycle, 2: car}
        mvs = [
            MovementAnalysis(1, MovementSignal.SUDDEN_STOP, 2.0),  # impact evidence
            MovementAnalysis(2, MovementSignal.NORMAL, 5.0),
        ]
        score = _run_n(detector, tracked, mvs, [], n=10)
        assert score.total > 0, "bicycle+car overlap with impact evidence should score > 0"

    def test_truck_car_overlap_scores(self, detector):
        """truck + car overlap with impact evidence should score."""
        from core.models import MovementSignal, MovementAnalysis
        truck = _make_tracked(1, "truck", x1=0, y1=0, x2=100, y2=80, speed=25.0)
        car = _make_tracked(2, "car", x1=40, y1=0, x2=140, y2=80)
        tracked = {1: truck, 2: car}
        mvs = [
            MovementAnalysis(1, MovementSignal.SUDDEN_STOP, 2.0),  # impact evidence
            MovementAnalysis(2, MovementSignal.NORMAL, 5.0),
        ]
        score = _run_n(detector, tracked, mvs, [], n=10)
        assert score.total > 0

    def test_motorcycle_car_overlap_scores(self, detector):
        """motorcycle + car overlap with impact evidence should score."""
        from core.models import MovementSignal, MovementAnalysis
        moto = _make_tracked(1, "motorcycle", x1=0, y1=0, x2=100, y2=80, speed=25.0)
        car = _make_tracked(2, "car", x1=40, y1=0, x2=140, y2=80)
        tracked = {1: moto, 2: car}
        mvs = [
            MovementAnalysis(1, MovementSignal.SUDDEN_STOP, 2.0),  # impact evidence
            MovementAnalysis(2, MovementSignal.NORMAL, 5.0),
        ]
        score = _run_n(detector, tracked, mvs, [], n=10)
        assert score.total > 0


# =============================================================================
# TASK 4b - non-road vehicles do NOT cause road-collision scores
# =============================================================================

class TestNonRoadVehiclesExcluded:
    """airplane, train, boat must NOT contribute to vehicle-overlap scoring."""

    @pytest.fixture
    def detector(self):
        from ai.accident_detector import AccidentDetector
        return AccidentDetector()

    def _overlap_score_for(self, detector, class_a, class_b):
        """Compute score for two overlapping objects of given classes."""
        from core.models import MovementSignal, MovementAnalysis
        a = _make_tracked(1, class_a, x1=0, y1=0, x2=100, y2=80)
        b = _make_tracked(2, class_b, x1=40, y1=0, x2=140, y2=80)
        tracked = {1: a, 2: b}
        mvs = [
            MovementAnalysis(1, MovementSignal.NORMAL, 5.0),
            MovementAnalysis(2, MovementSignal.NORMAL, 5.0),
        ]
        return _run_n(detector, tracked, mvs, [], n=10)

    def test_airplane_car_no_road_collision_score(self, detector):
        score = self._overlap_score_for(detector, "airplane", "car")
        assert score.total == 0, (
            "airplane+car overlap must NOT produce road-collision score"
        )

    def test_boat_car_no_road_collision_score(self, detector):
        score = self._overlap_score_for(detector, "boat", "car")
        assert score.total == 0, (
            "boat+car overlap must NOT produce road-collision score"
        )

    def test_train_car_no_road_collision_score(self, detector):
        score = self._overlap_score_for(detector, "train", "car")
        assert score.total == 0, (
            "train+car overlap must NOT produce road-collision score"
        )

    def test_airplane_airplane_no_score(self, detector):
        score = self._overlap_score_for(detector, "airplane", "airplane")
        assert score.total == 0

    def test_train_boat_no_score(self, detector):
        score = self._overlap_score_for(detector, "train", "boat")
        assert score.total == 0


# =============================================================================
# TASK 4c - person fall detection is preserved
# =============================================================================

class TestPersonFallPreserved:
    """Person fall detection must remain functional after the expansion."""

    @pytest.fixture
    def detector(self):
        from ai.accident_detector import AccidentDetector
        return AccidentDetector()

    def test_person_fall_still_scores(self, detector):
        person = _make_tracked(1, "person")
        tracked = {1: person}
        score = _run_n(detector, tracked, [], fallen_ids=[1], n=10)
        assert score.total > 0, "person fall must still contribute to score"

    def test_person_not_vehicle_pair(self, detector):
        """A lone person with no falls and no vehicle interactions scores 0."""
        from core.models import MovementSignal, MovementAnalysis
        person = _make_tracked(1, "person")
        tracked = {1: person}
        mvs = [MovementAnalysis(1, MovementSignal.NORMAL, 5.0)]
        score = detector.evaluate(tracked, mvs, [])
        assert score.total == 0


# =============================================================================
# TASK 5 - tracking: all classes get track IDs
# =============================================================================

class TestTrackingAllClasses:
    """CentroidTracker must assign IDs to all 9 transportation classes."""

    ALL_CLASSES = [
        ("person", 0),
        ("bicycle", 1),
        ("car", 2),
        ("motorcycle", 3),
        ("airplane", 4),
        ("bus", 5),
        ("train", 6),
        ("truck", 7),
        ("boat", 8),
    ]

    def test_all_classes_receive_track_ids(self):
        from ai.tracker import CentroidTracker
        from core.models import BBox, Detection

        tracker = CentroidTracker()
        detections = [
            Detection(
                class_id=cls_id,
                class_name=cls_name,
                confidence=0.9,
                bbox=BBox(i * 60, 0, i * 60 + 50, 50),
            )
            for i, (cls_name, cls_id) in enumerate(self.ALL_CLASSES)
        ]
        tracked = tracker.update(detections)
        assert len(tracked) == len(self.ALL_CLASSES), (
            "All 9 classes must receive a tracking entry"
        )
        for obj in tracked.values():
            assert obj.track_id is not None

    def test_track_label_format(self):
        """Tracked objects expose class_name + track_id for the overlay label."""
        from ai.tracker import CentroidTracker
        from core.models import BBox, Detection

        tracker = CentroidTracker()
        det = Detection(
            class_id=1,
            class_name="bicycle",
            confidence=0.9,
            bbox=BBox(0, 0, 50, 50),
        )
        tracked = tracker.update([det])
        obj = list(tracked.values())[0]
        label = f"{obj.class_name} #{obj.track_id}"
        assert label.startswith("bicycle #")

    def test_airplane_gets_track_id(self):
        from ai.tracker import CentroidTracker
        from core.models import BBox, Detection

        tracker = CentroidTracker()
        det = Detection(
            class_id=4,
            class_name="airplane",
            confidence=0.85,
            bbox=BBox(10, 10, 100, 60),
        )
        tracked = tracker.update([det])
        obj = list(tracked.values())[0]
        assert obj.class_name == "airplane"
        assert obj.track_id >= 0
