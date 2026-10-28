"""
backend/routes/video.py
MJPEG video feed endpoint for real-time browser preview.
"""

from __future__ import annotations

import asyncio
from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from backend.frame_stream import get_latest_jpeg

router = APIRouter(tags=["video"])


@router.get("/api/video_feed")
async def video_feed() -> StreamingResponse:
    """Stream live annotated frames as multipart MJPEG."""
    async def frame_generator():
        while True:
            frame_bytes = get_latest_jpeg()
            if frame_bytes:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + frame_bytes
                    + b"\r\n"
                )
            await asyncio.sleep(0.04)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
