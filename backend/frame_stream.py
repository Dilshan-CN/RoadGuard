"""
backend/frame_stream.py
Thread-safe frame buffer for streaming live annotated video to the dashboard.
"""

from __future__ import annotations

import threading
from typing import Optional
import cv2
import numpy as np

_latest_jpeg: Optional[bytes] = None
_lock = threading.Lock()


def update_frame(frame: np.ndarray) -> None:
    """Encode BGR frame as JPEG and store in global buffer."""
    global _latest_jpeg
    success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if success:
        with _lock:
            _latest_jpeg = encoded.tobytes()


def get_latest_jpeg() -> Optional[bytes]:
    """Retrieve the latest JPEG frame bytes."""
    with _lock:
        return _latest_jpeg
