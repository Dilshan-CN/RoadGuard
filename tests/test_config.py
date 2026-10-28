"""Tests for configuration loading."""

import os
import tempfile
import textwrap
from pathlib import Path

import pytest
import yaml

from core.config import Config, get_config, load_config, reset_config


@pytest.fixture(autouse=True)
def _reset():
    reset_config()
    yield
    reset_config()


def _write_config(tmp_path: Path, data: dict) -> str:
    p = tmp_path / "config.yaml"
    p.write_text(yaml.dump(data))
    return str(p)


def test_load_config_returns_dict(tmp_path):
    path = _write_config(tmp_path, {"detection": {"model": "yolov8n.pt"}})
    data = load_config(path)
    assert isinstance(data, dict)
    assert data["detection"]["model"] == "yolov8n.pt"


def test_config_section_access(tmp_path):
    path = _write_config(tmp_path, {
        "detection": {"model": "yolov8n.pt", "confidence_threshold": 0.5},
        "alerts": {"cooldown_seconds": 15},
    })
    cfg = Config(path)
    assert cfg.detection["model"] == "yolov8n.pt"
    assert cfg.detection["confidence_threshold"] == 0.5
    assert cfg.alerts["cooldown_seconds"] == 15


def test_config_nested_get(tmp_path):
    path = _write_config(tmp_path, {
        "accident_detection": {"scores": {"collision": 50}}
    })
    cfg = Config(path)
    assert cfg.get_nested("accident_detection", "scores", "collision") == 50
    assert cfg.get_nested("missing", "key", default=42) == 42


def test_config_missing_file():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path/config.yaml")


def test_singleton_reuse(tmp_path):
    path = _write_config(tmp_path, {"detection": {"model": "abc.pt"}})
    os.environ["ROADGUARD_CONFIG"] = path
    c1 = get_config()
    c2 = get_config()
    assert c1 is c2
    del os.environ["ROADGUARD_CONFIG"]


def test_default_sections_present():
    """The real config.yaml must have all required sections."""
    cfg = Config()  # loads real config.yaml
    assert "model" in cfg.detection
    assert "incident_threshold" in cfg.accident_detection
    assert "cooldown_seconds" in cfg.alerts
    assert "scores" in cfg.accident_detection
