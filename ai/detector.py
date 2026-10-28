"""
ai/detector.py
YOLO-based object detector.  Returns a list of Detection objects per frame.
Keeps detection completely separate from any decision / scoring logic.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from core.config import get_config
from core.logger import get_logger
from core.models import BBox, Detection

logger = get_logger(__name__)

# COCO class names (index = class_id)
_COCO_NAMES: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


class Detector:
    """Wraps an Ultralytics YOLO model and returns Detection objects."""

    def __init__(self, model_path: Optional[str] = None):
        cfg = get_config()
        det = cfg.detection
        self._conf_threshold = float(det.get("confidence_threshold", 0.4))
        self._device = str(det.get("device", "cpu"))
        self._target_class_ids: List[int] = list(det.get("class_ids", [0, 2, 3, 5, 7]))
        model_name = model_path or str(det.get("model", "yolov8n.pt"))

        # Allow model to live in the models/ subfolder
        model_file = Path(model_name)
        if not model_file.exists():
            candidate = Path("models") / model_name
            if candidate.exists():
                model_name = str(candidate)

        logger.info("Loading YOLO model: %s on device=%s", model_name, self._device)
        try:
            from ultralytics import YOLO  # type: ignore
            self._model = YOLO(model_name)
        except Exception as exc:
            logger.error("Failed to load YOLO model: %s", exc)
            raise

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Run inference on a BGR frame (with CLAHE low-light enhancement), return filtered detections."""
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        # to enhance features in low-light / nighttime conditions.
        avg_brightness = 128.0 # default
        try:
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
            avg_brightness = np.mean(l_channel)
            
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            cl = clahe.apply(l_channel)
            merged = cv2.merge((cl, a_channel, b_channel))
            enhanced_frame = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        except Exception as exc:
            logger.warning("CLAHE enhancement failed, falling back to original frame: %s", exc)
            enhanced_frame = frame

        # Dynamic Confidence Thresholding
        # If the frame is dark, YOLO struggles. We lower the confidence requirement
        # by up to 0.15 (e.g. from 0.30 -> 0.15) to maintain detection recall.
        dynamic_conf = self._conf_threshold
        if avg_brightness < 80:
            # Scale reduction based on how dark it is (0 brightness = full -0.15 drop)
            darkness_factor = (80 - avg_brightness) / 80
            dynamic_conf = max(0.10, self._conf_threshold - (0.15 * darkness_factor))

        try:
            results = self._model(
                enhanced_frame,
                conf=dynamic_conf,
                device=self._device,
                verbose=False,
            )
        except Exception as exc:
            logger.warning("Inference error: %s", exc)
            return []

        detections: List[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                if cls_id not in self._target_class_ids:
                    continue
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].tolist()
                bbox = BBox(x1=xyxy[0], y1=xyxy[1], x2=xyxy[2], y2=xyxy[3])
                class_name = _COCO_NAMES[cls_id] if cls_id < len(_COCO_NAMES) else str(cls_id)
                detections.append(Detection(
                    class_id=cls_id,
                    class_name=class_name,
                    confidence=conf,
                    bbox=bbox,
                ))
        return detections
