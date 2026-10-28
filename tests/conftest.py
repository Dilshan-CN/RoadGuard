import pytest
from core.config import get_config, reset_config
import os

@pytest.fixture(autouse=True)
def isolate_recordings_dir(tmp_path):
    """
    Ensure all tests use a temporary directory for evidence and logs,
    preventing test artifacts (like mocked INCIDENT_IDS.txt) from 
    polluting the real recordings directory.
    Also isolates the incident counter so tests never increment the
    production .incident_counter at the project root.
    """
    test_dir = str(tmp_path / "recordings/incidents")
    os.environ["ROADGUARD_TEST_INCIDENTS_DIR"] = test_dir

    # Redirect the incident ID counter to a temp file so tests
    # never touch the real .incident_counter
    counter_file = str(tmp_path / ".incident_counter")
    os.environ["ROADGUARD_INCIDENT_COUNTER"] = counter_file

    yield

    # Cleanup env vars
    if "ROADGUARD_TEST_INCIDENTS_DIR" in os.environ:
        del os.environ["ROADGUARD_TEST_INCIDENTS_DIR"]
    if "ROADGUARD_INCIDENT_COUNTER" in os.environ:
        del os.environ["ROADGUARD_INCIDENT_COUNTER"]
