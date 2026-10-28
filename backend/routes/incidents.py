"""
backend/routes/incidents.py
FastAPI routes for incident management.
"""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException

from backend.database.database import get_db

router = APIRouter(prefix="/api/incidents", tags=["incidents"])


@router.get("", response_model=List[Dict[str, Any]])
async def list_incidents(limit: int = 50):
    """Return the most recent incidents."""
    db = get_db()
    incidents = await db.list_all(limit=limit)
    return [i.to_dict() for i in incidents]


@router.get("/{incident_id}", response_model=Dict[str, Any])
async def get_incident(incident_id: str):
    """Return a single incident by ID."""
    db = get_db()
    incident = await db.get(incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return incident.to_dict()


@router.post("/{incident_id}/acknowledge", response_model=Dict[str, Any])
async def acknowledge_incident(incident_id: str):
    """Acknowledge an incident."""
    db = get_db()
    incident = await db.acknowledge(incident_id)
    if incident is None:
        raise HTTPException(status_code=404, detail="Incident not found")
    return incident.to_dict()
