import pytest
import numpy as np
from unittest.mock import patch
from ai.evidence import EvidenceSaver
from core.models import Incident, IncidentType
import cv2

@pytest.fixture
def evidence_saver():
    return EvidenceSaver()

@pytest.fixture
def dummy_incident():
    return Incident(
        incident_type=IncidentType.COLLISION,
        score=100.0,
        score_breakdown={"collision": 100.0},
        signals=["collision"],
        frame_number=10,
        involved_track_ids=[1, 2]
    )

def test_evidence_saves_buffered_frame(evidence_saver, dummy_incident):
    current_frame = np.zeros((10, 10, 3), dtype=np.uint8)
    
    # Create a buffer of 10 frames, where each frame is uniquely filled with its index
    frame_buffer = [np.full((10, 10, 3), fill_value=i, dtype=np.uint8) for i in range(10)]
    
    with patch("cv2.imwrite") as mock_imwrite:
        evidence_saver.save(dummy_incident, current_frame, frame_buffer)
        
        mock_imwrite.assert_called_once()
        args, _ = mock_imwrite.call_args
        saved_path, saved_frame = args
        
        assert "incident_frame.jpg" in saved_path
        
        # We expect it to save frame_buffer[-4] (pre_incident_offset=4),
        # which is index 6 since buffer length is 10
        expected_frame = frame_buffer[-4]
        np.testing.assert_array_equal(saved_frame, expected_frame)

def test_evidence_saves_buffered_frame_short_buffer(evidence_saver, dummy_incident):
    current_frame = np.zeros((10, 10, 3), dtype=np.uint8)
    
    # Create a buffer of 4 frames
    frame_buffer = [np.full((10, 10, 3), fill_value=i, dtype=np.uint8) for i in range(4)]
    
    with patch("cv2.imwrite") as mock_imwrite:
        evidence_saver.save(dummy_incident, current_frame, frame_buffer)
        
        mock_imwrite.assert_called_once()
        args, _ = mock_imwrite.call_args
        saved_path, saved_frame = args
        
        # We expect it to save frame_buffer[-4] (the very first frame)
        expected_frame = frame_buffer[0]
        np.testing.assert_array_equal(saved_frame, expected_frame)

def test_evidence_fallback_current_frame_empty_buffer(evidence_saver, dummy_incident):
    current_frame = np.full((10, 10, 3), fill_value=255, dtype=np.uint8)
    
    with patch("cv2.imwrite") as mock_imwrite:
        # Buffer is empty list
        evidence_saver.save(dummy_incident, current_frame, [])
        
        mock_imwrite.assert_called_once()
        args, _ = mock_imwrite.call_args
        saved_path, saved_frame = args
        
        np.testing.assert_array_equal(saved_frame, current_frame)

def test_evidence_fallback_current_frame_none_buffer(evidence_saver, dummy_incident):
    current_frame = np.full((10, 10, 3), fill_value=255, dtype=np.uint8)
    
    with patch("cv2.imwrite") as mock_imwrite:
        # Buffer is None
        evidence_saver.save(dummy_incident, current_frame, None)
        
        mock_imwrite.assert_called_once()
        args, _ = mock_imwrite.call_args
        saved_path, saved_frame = args
        
        np.testing.assert_array_equal(saved_frame, current_frame)
