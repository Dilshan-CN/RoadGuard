import math
import time
import pytest
from unittest.mock import patch

from ai.tracker import CentroidTracker
from core.models import BBox, Detection

def test_fast_movement_keeps_id():
    """
    Test that a fast-moving object keeps its track ID because the 
    predictive centroid logic expects it to be far away,
    bypassing the max_distance=100 threshold limit on raw distance.
    """
    tracker = CentroidTracker()
    tracker.max_distance = 100.0
    
    # Frame 1: Object at (0, 0)
    det1 = Detection(class_id=2, class_name="car", bbox=BBox(-10, -10, 10, 10), confidence=0.9)
    tracked = tracker.update([det1])
    assert len(tracked) == 1
    tid = list(tracked.keys())[0]
    
    # Fake time and observation to build velocity
    obj = tracked[tid]
    obj.observation_time = time.monotonic() - 0.1
    # Needs two points in history to calculate dx, dy
    obj.center_history.insert(0, (-20, 0)) 
    # Velocity is 20 pixels over 0.1 seconds (200 px/s)
    # Give it a speed_history to activate prediction
    obj.speed_history = [200.0]
    
    # Frame 2: Object has moved to (120, 0), which is > max_distance (100) from (0,0)
    # Without prediction, it would be dropped. With prediction, it expects the object
    # around (0,0) + direction * speed * dt.
    # We'll use a mocked time to ensure dt_now matches expectation.
    with patch("time.monotonic") as mock_time:
        mock_time.return_value = obj.observation_time + 0.6  # 0.6 seconds passed
        # Predicted movement: speed 200 * 0.6 = 120 pixels.
        # Predicted center = (120, 0). 
        # Actual new center = (120, 0).
        # Distance = 0 < 100 max_distance.
        det2 = Detection(class_id=2, class_name="car", bbox=BBox(110, -10, 130, 10), confidence=0.9)
        tracked2 = tracker.update([det2])
        
        # Should keep the same ID!
        assert len(tracked2) == 1
        assert list(tracked2.keys())[0] == tid

def test_nearby_separate_objects_do_not_steal_ids():
    """
    Test that if a fast object moves predictably near a stationary object,
    it matches its own predicted centroid and does not steal the stationary object's ID.
    """
    tracker = CentroidTracker()
    tracker.max_distance = 100.0
    
    # Track 0: stationary at (0,0)
    det0 = Detection(class_id=2, class_name="car", bbox=BBox(-10, -10, 10, 10), confidence=0.9)
    # Track 1: moving fast from (-200, 50) to (-100, 50)
    det1 = Detection(class_id=2, class_name="car", bbox=BBox(-110, 40, -90, 60), confidence=0.9)
    
    tracked = tracker.update([det0, det1])
    assert len(tracked) == 2
    
    # Setup state manually for testing
    t0_id = [t for t, obj in tracked.items() if obj.bbox.x1 == -10][0]
    t1_id = [t for t, obj in tracked.items() if obj.bbox.x1 == -110][0]
    
    tracked[t0_id].observation_time = time.monotonic() - 0.1
    tracked[t0_id].center_history.insert(0, (0, 0))
    tracked[t0_id].speed_history = [0.0]
    
    tracked[t1_id].observation_time = time.monotonic() - 0.1
    tracked[t1_id].center_history.insert(0, (-200, 50)) # dx=100
    tracked[t1_id].speed_history = [1000.0]
    
    # Next frame (dt=0.1s):
    # Track 1 moving fast, expected at (0, 50).
    # New detections: one at (0, 0) [Stationary], one at (0, 50) [Fast]
    det0_next = Detection(class_id=2, class_name="car", bbox=BBox(-10, -10, 10, 10), confidence=0.9)
    det1_next = Detection(class_id=2, class_name="car", bbox=BBox(-10, 40, 10, 60), confidence=0.9)
    
    with patch("time.monotonic") as mock_time:
        mock_time.return_value = tracked[t0_id].observation_time + 0.1
        
        # Before prediction, det1_next (0, 50) is only 50 pixels away from t0's old center (0,0).
        # Without prediction, it might steal t0's ID or cause confusion.
        # With prediction, t1 is predicted at (0, 50), distance=0.
        tracked_next = tracker.update([det0_next, det1_next])
        
        # Verify IDs were retained correctly
        assert len(tracked_next) == 2
        
        # t0_id should still be at (0,0)
        assert tracked_next[t0_id].bbox.center == (0, 0)
        # t1_id should be at (0,50)
        assert tracked_next[t1_id].bbox.center == (0, 50)
