"""
backend/main.py
FastAPI application entry-point.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.routes.incidents import router as incidents_router
from backend.routes.system import router as system_router
from backend.routes.video import router as video_router
from core.config import get_config
from core.logger import get_logger

logger = get_logger(__name__)

cfg = get_config()
cors_origins = cfg.backend.get("cors_origins", ["http://localhost:5173"])

app = FastAPI(
    title="RoadGuard AI",
    description="Prototype road anomaly detection dashboard API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(system_router)
app.include_router(incidents_router)
app.include_router(video_router)


@app.on_event("startup")
async def startup_event() -> None:
    logger.info("RoadGuard AI backend started")


@app.on_event("shutdown")
async def shutdown_event() -> None:
    logger.info("RoadGuard AI backend stopping")
