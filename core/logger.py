"""
Centralised logging setup for RoadGuard AI.
Call get_logger(__name__) in every module.
"""

import logging
import os
import sys
from pathlib import Path
from typing import Optional

from core.config import get_config


_configured = False


def _setup_logging() -> None:
    global _configured
    if _configured:
        return

    cfg = get_config()
    # ROADGUARD_LOG_LEVEL env var takes priority over config.yaml
    level_name = (
        os.environ.get("ROADGUARD_LOG_LEVEL")
        or cfg.logging.get("level", "INFO")
    ).upper()
    level = getattr(logging, level_name, logging.INFO)
    log_file = cfg.logging.get("file", "roadguard.log")

    fmt = "%(asctime)s [%(levelname)s] %(name)s – %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"

    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
    ]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(level=level, format=fmt, datefmt=date_fmt, handlers=handlers)
    # basicConfig is a no-op when handlers already exist (e.g. uvicorn registers
    # handlers before us).  Explicitly set root level so DEBUG propagates.
    logging.getLogger().setLevel(level)
    _configured = True


def get_logger(name: str) -> logging.Logger:
    _setup_logging()
    return logging.getLogger(name)
