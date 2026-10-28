"""
alerts/emergency_service.py

⚠️  SIMULATION ONLY ⚠️
This module simulates emergency dispatch notifications.
No real calls, SMS, or API requests are made to police or ambulance services.
This is a hackathon prototype – do NOT connect real emergency APIs.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from core.logger import get_logger
from core.models import Incident, IncidentType

logger = get_logger(__name__)


class EmergencyDispatch:
    """
    Simulated emergency dispatch.  All methods log and return a fake
    reference number.  Nothing is sent externally.
    """

    def notify_police(self, incident: Incident, location: str = "Unknown") -> str:
        ref = f"POLICE-SIM-{incident.incident_id}"
        logger.info(
            "[SIMULATED] Police notification sent | ref=%s | incident=%s | location=%s",
            ref,
            incident.incident_type.value,
            location,
        )
        return ref

    def notify_ambulance(self, incident: Incident, location: str = "Unknown") -> str:
        ref = f"AMBU-SIM-{incident.incident_id}"
        logger.info(
            "[SIMULATED] Ambulance notification sent | ref=%s | incident=%s | location=%s",
            ref,
            incident.incident_type.value,
            location,
        )
        return ref

    def notify_roadside(self, incident: Incident, location: str = "Unknown") -> str:
        ref = f"ROAD-SIM-{incident.incident_id}"
        logger.info(
            "[SIMULATED] Roadside assistance notification sent | ref=%s | incident=%s | location=%s",
            ref,
            incident.incident_type.value,
            location,
        )
        return ref

    def auto_dispatch(self, incident: Incident, location: str = "Unknown") -> dict:
        """Decide which services to notify based on incident type (simulation)."""
        refs = {}
        if incident.incident_type in (IncidentType.COLLISION, IncidentType.PERSON_FALL):
            refs["police"] = self.notify_police(incident, location)
            refs["ambulance"] = self.notify_ambulance(incident, location)
        elif incident.incident_type == IncidentType.SUDDEN_STOP:
            refs["roadside"] = self.notify_roadside(incident, location)
        else:
            refs["police"] = self.notify_police(incident, location)
        return refs
