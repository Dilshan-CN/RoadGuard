import os
import shutil
import time
import numpy as np
import pytest

from core.models import IncidentScore
from ai.incident_engine import IncidentEngine
from core.config import reset_config, get_config

def setup_module():
    reset_config()

class DummyAccidentDetector:
    def __init__(self):
        self.threshold = 60.0

    def evaluate(self, tracked, movement, fallen):
        # Always return a high score to force an incident
        score = IncidentScore()
        score.add("overlap", 80.0)
        return score

    def dominant_type(self, score):
        from core.models import IncidentType
        return IncidentType.OVERLAP

def test_incident_index_file_created():
    engine = IncidentEngine()
    engine._accident = DummyAccidentDetector()
    engine._last_incident_time = 0.0 

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    detections = []

    tracked, incident = engine.process_frame(frame, detections)
    
    assert incident is not None
    
    index_file = os.path.join(os.environ.get("ROADGUARD_TEST_INCIDENTS_DIR"), "INCIDENT_IDS.txt")
    
    assert os.path.exists(index_file)

    with open(index_file, "r") as f:
        content = f.read()

    assert f"Incident ID: {incident.incident_id}" in content
    assert f"Type: {incident.incident_type.value}" in content
    assert f"Score: {incident.score}" in content
    assert "Time:" in content
    assert "Evidence:" in content
    assert "----------------------------------------" in content
    
    # Test that multiple incidents append
    engine._last_incident_time = 0.0 # reset cooldown
    tracked2, incident2 = engine.process_frame(frame, detections)
    
    with open(index_file, "r") as f:
        content2 = f.read()
        
    assert f"Incident ID: {incident.incident_id}" in content2
    assert f"Incident ID: {incident2.incident_id}" in content2
    
    lines = content2.splitlines()
    assert lines.count("----------------------------------------") == 2
