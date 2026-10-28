"""
scripts/download_model.py
Download YOLOv8n model weights to the models/ directory.
Run once before starting RoadGuard AI.

Usage:
    python scripts/download_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from core.logger import get_logger

logger = get_logger("download_model")


def main() -> None:
    models_dir = Path(__file__).parent.parent / "models"
    models_dir.mkdir(exist_ok=True)
    dest = models_dir / "yolov8n.pt"

    if dest.exists():
        logger.info("Model already exists at %s", dest)
        return

    logger.info("Downloading YOLOv8n weights via ultralytics…")
    try:
        from ultralytics import YOLO
        # Ultralytics auto-downloads to its cache; we just load it once
        model = YOLO("yolov8n.pt")
        # Copy/move to our models/ dir if it's not already there
        import shutil
        cache_path = Path(model.ckpt_path)
        if cache_path.exists() and cache_path != dest:
            shutil.copy2(cache_path, dest)
            logger.info("Copied model to %s", dest)
        else:
            logger.info("Model cached by ultralytics at %s", cache_path)
    except Exception as exc:
        logger.error("Download failed: %s", exc)
        sys.exit(1)

    logger.info("Done. Model saved to models/yolov8n.pt")


if __name__ == "__main__":
    main()
