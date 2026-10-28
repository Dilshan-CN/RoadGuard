"""
backend/routes/system.py
FastAPI routes for system health / status.
"""

from __future__ import annotations

import platform
import time
from typing import Any, Dict

from fastapi import APIRouter

from backend.database.database import get_db
from core.config import get_config

router = APIRouter(tags=["system"])

_start_time = time.time()


@router.get("/api/health")
async def health():
    return {"status": "ok", "uptime_seconds": round(time.time() - _start_time, 1)}


@router.get("/api/system/status")
async def system_status() -> Dict[str, Any]:
    db = get_db()
    cfg = get_config()
    incident_count = await db.count()
    return {
        "status": "running",
        "uptime_seconds": round(time.time() - _start_time, 1),
        "platform": platform.system(),
        "python_version": platform.python_version(),
        "incident_count": incident_count,
        "model": cfg.detection.get("model", "yolov8n.pt"),
        "device": cfg.detection.get("device", "cpu"),
        "alert_cooldown_seconds": cfg.alerts.get("cooldown_seconds", 30),
        "incident_threshold": cfg.accident_detection.get("incident_threshold", 60),
    }
