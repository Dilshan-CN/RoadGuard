"""Tests for IncidentScore model and scoring arithmetic."""

import pytest

from core.models import IncidentScore, IncidentType, Incident, IncidentStatus


def test_incident_score_add():
    s = IncidentScore()
    s.add("collision", 50)
    s.add("overlap", 20)
    assert s.total == 70
    assert s.breakdown["collision"] == 50
    assert s.breakdown["overlap"] == 20


def test_incident_score_cumulative():
    s = IncidentScore()
    s.add("sudden_stop", 20)
    s.add("sudden_stop", 20)  # same key
    assert s.total == 40
    assert s.breakdown["sudden_stop"] == 40
    # signals list deduplicates
    assert s.signals.count("sudden_stop") == 1


def test_incident_score_signals_order():
    s = IncidentScore()
    s.add("overlap", 20)
    s.add("collision", 50)
    assert s.signals == ["overlap", "collision"]


def test_incident_to_dict():
    inc = Incident(
        incident_id="abc123",
        score=70.0,
        score_breakdown={"collision": 50, "overlap": 20},
        signals=["collision", "overlap"],
    )
    d = inc.to_dict()
    assert d["incident_id"] == "abc123"
    assert d["score"] == 70.0
    assert d["status"] == "active"
    assert d["acknowledged_at"] is None


def test_incident_default_status():
    inc = Incident()
    assert inc.status == IncidentStatus.ACTIVE


def test_incident_unique_ids():
    ids = {Incident().incident_id for _ in range(20)}
    assert len(ids) == 20


def test_incident_score_empty():
    s = IncidentScore()
    assert s.total == 0.0
    assert s.breakdown == {}
    assert s.signals == []
