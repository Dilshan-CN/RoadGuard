"""
backend/database/database.py
In-memory incident store (no external DB needed for the hackathon prototype).
Thread-safe with a simple asyncio.Lock.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Dict, List, Optional

from core.models import Incident, IncidentStatus


class IncidentDatabase:
    """Very simple in-memory store.  Replace with SQLite/PostgreSQL later."""

    def __init__(self):
        self._incidents: Dict[str, Incident] = {}
        self._lock = asyncio.Lock()

    async def add(self, incident: Incident) -> None:
        async with self._lock:
            self._incidents[incident.incident_id] = incident

    async def get(self, incident_id: str) -> Optional[Incident]:
        async with self._lock:
            return self._incidents.get(incident_id)

    async def list_all(self, limit: int = 50) -> List[Incident]:
        async with self._lock:
            items = sorted(
                self._incidents.values(),
                key=lambda i: i.timestamp,
                reverse=True,
            )
            return items[:limit]

    async def acknowledge(self, incident_id: str) -> Optional[Incident]:
        async with self._lock:
            inc = self._incidents.get(incident_id)
            if inc is None:
                return None
            inc.status = IncidentStatus.ACKNOWLEDGED
            inc.acknowledged_at = datetime.utcnow()
            return inc

    async def count(self) -> int:
        async with self._lock:
            return len(self._incidents)

    # Sync convenience – for use outside async contexts (e.g. from the AI pipeline)
    def add_sync(self, incident: Incident) -> None:
        self._incidents[incident.incident_id] = incident


# Module-level singleton
_db: Optional[IncidentDatabase] = None


def get_db() -> IncidentDatabase:
    global _db
    if _db is None:
        _db = IncidentDatabase()
    return _db
