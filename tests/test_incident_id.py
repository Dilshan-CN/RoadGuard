import os
import pytest
from core.models import Incident, generate_incident_id


def _counter_file() -> str:
    """Return the counter file path currently in use (respects env var)."""
    return os.environ.get("ROADGUARD_INCIDENT_COUNTER", ".incident_counter")


def test_first_incident_is_000001():
    """First incident in an isolated run must be 000001."""
    inc = Incident()
    assert inc.incident_id == "000001", f"Expected 000001, got {inc.incident_id}"


def test_second_incident_is_000002():
    """Second incident in the same run must be 000002."""
    inc1 = Incident()
    inc2 = Incident()
    assert inc1.incident_id == "000001"
    assert inc2.incident_id == "000002"


def test_ids_always_six_digits():
    """IDs must always be exactly 6 digits."""
    for _ in range(5):
        inc = Incident()
        assert len(inc.incident_id) == 6
        assert inc.incident_id.isdigit()


def test_restart_continues_numbering(tmp_path):
    """Simulate restart: pre-seed the counter file and confirm numbering resumes."""
    counter = str(tmp_path / ".restart_counter")
    os.environ["ROADGUARD_INCIDENT_COUNTER"] = counter

    with open(counter, "w") as f:
        f.write("10")

    inc = Incident()
    assert inc.incident_id == "000011", f"Expected 000011, got {inc.incident_id}"


def test_deleted_recordings_do_not_reset_counter():
    """Deleting recording dirs must not reset the counter (it lives in the counter file)."""
    inc1 = Incident()
    assert inc1.incident_id == "000001"

    # Simulate counter manually jumping to 50 (as if old recordings were deleted)
    with open(_counter_file(), "w") as f:
        f.write("50")

    inc51 = Incident()
    assert inc51.incident_id == "000051"


def test_counter_survives_across_calls():
    """Each generate_incident_id call must increment the persisted counter."""
    id1 = generate_incident_id()
    id2 = generate_incident_id()
    id3 = generate_incident_id()
    assert int(id2) == int(id1) + 1
    assert int(id3) == int(id2) + 1

