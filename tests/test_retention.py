"""
tests/test_retention.py
Recording retention tests for EvidenceSaver.

Section A: Unlimited-retention tests (requirements 1-10) -- production policy.
Section B: Bounded-retention tests (non-zero max_saved) -- code-path coverage.
"""

import os
import shutil
import numpy as np
import pytest

from ai.evidence import EvidenceSaver
from core.models import Incident, IncidentType
from core.config import get_config, reset_config


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_saver(tmp_path, max_saved=0):
    saver = EvidenceSaver.__new__(EvidenceSaver)
    from pathlib import Path
    saver._save_dir = Path(tmp_path) / 'recordings' / 'incidents'
    saver._save_frame = True
    saver._save_metadata = False
    saver._pre_incident_offset = 0
    saver._max_saved = max_saved
    saver._unlimited = max_saved == 0
    return saver


def _make_dirs(base, numbers):
    for n in numbers:
        (base / f'{n:06d}').mkdir(parents=True, exist_ok=True)


def _listing(base):
    return sorted(
        p.name for p in base.iterdir()
        if p.is_dir() and p.name.isdigit() and len(p.name) == 6
    )


def _non_dir_names(base):
    return [
        p.name for p in base.iterdir()
        if not (p.is_dir() and p.name.isdigit() and len(p.name) == 6)
    ]


BLACK_FRAME = np.zeros((10, 10, 3), dtype=np.uint8)


# ===========================================================================
# SECTION A -- UNLIMITED RETENTION (max_saved = 0)
# ===========================================================================

def test_unlimited_10_recordings_all_remain(tmp_path):
    saver = _make_saver(tmp_path, max_saved=0)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    _make_dirs(saver._save_dir, range(1, 11))
    saver._cleanup_old_recordings()
    remaining = _listing(saver._save_dir)
    assert len(remaining) == 10
    assert remaining == [f'{n:06d}' for n in range(1, 11)]


def test_unlimited_11_recordings_all_remain(tmp_path):
    saver = _make_saver(tmp_path, max_saved=0)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    _make_dirs(saver._save_dir, range(1, 12))
    saver._cleanup_old_recordings()
    remaining = _listing(saver._save_dir)
    assert len(remaining) == 11
    assert remaining == [f'{n:06d}' for n in range(1, 12)]


def test_unlimited_100_recordings_all_remain(tmp_path):
    saver = _make_saver(tmp_path, max_saved=0)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    _make_dirs(saver._save_dir, range(1, 101))
    saver._cleanup_old_recordings()
    remaining = _listing(saver._save_dir)
    assert len(remaining) == 100


def test_unlimited_150_recordings_all_remain(tmp_path):
    saver = _make_saver(tmp_path, max_saved=0)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    _make_dirs(saver._save_dir, range(1, 151))
    saver._cleanup_old_recordings()
    remaining = _listing(saver._save_dir)
    assert len(remaining) == 150


def test_unlimited_cleanup_is_noop(tmp_path):
    saver = _make_saver(tmp_path, max_saved=0)
    assert saver._unlimited is True
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    _make_dirs(saver._save_dir, range(1, 201))
    before = _listing(saver._save_dir)
    saver._cleanup_old_recordings()
    saver._cleanup_old_recordings()
    saver._cleanup_old_recordings()
    after = _listing(saver._save_dir)
    assert before == after


def test_incident_counter_survives_unlimited_save(tmp_path):
    counter_path = os.environ.get('ROADGUARD_INCIDENT_COUNTER', '.incident_counter')
    with open(counter_path, 'w') as f:
        f.write('50')
    saver = _make_saver(tmp_path, max_saved=0)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    for _ in range(15):
        inc = Incident(incident_type=IncidentType.COLLISION, score=80.0)
        saver.save(inc, BLACK_FRAME, [])
    with open(counter_path) as f:
        value = f.read().strip()
    assert value.isdigit()
    assert int(value) >= 50


def test_incident_ids_txt_not_deleted_by_unlimited_saver(tmp_path):
    saver = _make_saver(tmp_path, max_saved=0)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    sentinel = saver._save_dir / 'INCIDENT_IDS.txt'
    sentinel.write_text('sentinel')
    _make_dirs(saver._save_dir, range(1, 101))
    saver._cleanup_old_recordings()
    assert sentinel.exists()
    assert sentinel.read_text() == 'sentinel'


def test_sequential_6digit_recording_numbers(tmp_path):
    from core.models import generate_incident_id
    counter_path = os.environ.get('ROADGUARD_INCIDENT_COUNTER', '.incident_counter')
    with open(counter_path, 'w') as f:
        f.write('0')
    ids = [generate_incident_id() for _ in range(5)]
    assert ids == ['000001', '000002', '000003', '000004', '000005']


def test_deleted_numbers_never_reused_unlimited(tmp_path):
    from core.models import generate_incident_id
    counter_path = os.environ.get('ROADGUARD_INCIDENT_COUNTER', '.incident_counter')
    with open(counter_path, 'w') as f:
        f.write('20')
    saver = _make_saver(tmp_path, max_saved=0)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    next_id = generate_incident_id()
    assert next_id == '000021'
    next_id2 = generate_incident_id()
    assert next_id2 == '000022'


def test_save_unlimited_no_deletion(tmp_path):
    saver = _make_saver(tmp_path, max_saved=0)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    for _ in range(12):
        inc = Incident(incident_type=IncidentType.COLLISION, score=90.0)
        saver.save(inc, BLACK_FRAME, [])
    remaining = _listing(saver._save_dir)
    assert len(remaining) == 12


# ===========================================================================
# SECTION B -- BOUNDED RETENTION (non-zero max_saved)
# ===========================================================================

def test_cleanup_keeps_newest_10(tmp_path):
    saver = _make_saver(tmp_path, max_saved=10)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    _make_dirs(saver._save_dir, range(1, 16))
    assert len(_listing(saver._save_dir)) == 15
    saver._cleanup_old_recordings()
    remaining = _listing(saver._save_dir)
    assert remaining == [f'{n:06d}' for n in range(6, 16)]


def test_oldest_5_deleted(tmp_path):
    saver = _make_saver(tmp_path, max_saved=10)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    _make_dirs(saver._save_dir, range(1, 16))
    saver._cleanup_old_recordings()
    remaining = _listing(saver._save_dir)
    for n in range(1, 6):
        assert f'{n:06d}' not in remaining


def test_newest_10_survive(tmp_path):
    saver = _make_saver(tmp_path, max_saved=10)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    _make_dirs(saver._save_dir, range(1, 16))
    saver._cleanup_old_recordings()
    remaining = _listing(saver._save_dir)
    for n in range(6, 16):
        assert f'{n:06d}' in remaining


def test_rolling_deletion_one_more(tmp_path):
    saver = _make_saver(tmp_path, max_saved=10)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    _make_dirs(saver._save_dir, range(1, 16))
    saver._cleanup_old_recordings()
    (saver._save_dir / '000016').mkdir()
    saver._cleanup_old_recordings()
    remaining = _listing(saver._save_dir)
    assert remaining == [f'{n:06d}' for n in range(7, 17)]
    assert '000006' not in remaining


def test_future_recordings_never_deleted(tmp_path):
    saver = _make_saver(tmp_path, max_saved=5)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    _make_dirs(saver._save_dir, range(1, 7))
    saver._cleanup_old_recordings()
    remaining = _listing(saver._save_dir)
    assert remaining == ['000002', '000003', '000004', '000005', '000006']
    assert '000001' not in remaining


def test_non_dir_files_untouched(tmp_path):
    saver = _make_saver(tmp_path, max_saved=10)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    (saver._save_dir / '.counter').write_text('99')
    (saver._save_dir / 'INCIDENT_IDS.txt').write_text('test')
    (saver._save_dir / 'some_log.txt').write_text('log')
    _make_dirs(saver._save_dir, range(1, 16))
    saver._cleanup_old_recordings()
    non_dirs = _non_dir_names(saver._save_dir)
    assert '.counter' in non_dirs
    assert 'INCIDENT_IDS.txt' in non_dirs
    assert 'some_log.txt' in non_dirs


def test_cleanup_idempotent(tmp_path):
    saver = _make_saver(tmp_path, max_saved=10)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    _make_dirs(saver._save_dir, range(1, 16))
    saver._cleanup_old_recordings()
    first_pass = _listing(saver._save_dir)
    saver._cleanup_old_recordings()
    second_pass = _listing(saver._save_dir)
    assert first_pass == second_pass


def test_no_deletion_when_under_limit(tmp_path):
    saver = _make_saver(tmp_path, max_saved=10)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    _make_dirs(saver._save_dir, range(1, 11))
    saver._cleanup_old_recordings()
    remaining = _listing(saver._save_dir)
    assert len(remaining) == 10
    assert remaining == [f'{n:06d}' for n in range(1, 11)]


def test_no_deletion_when_one_less_than_limit(tmp_path):
    saver = _make_saver(tmp_path, max_saved=10)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    _make_dirs(saver._save_dir, range(1, 10))
    saver._cleanup_old_recordings()
    remaining = _listing(saver._save_dir)
    assert len(remaining) == 9


def test_deleted_ids_never_reused(tmp_path):
    counter_path = os.environ.get('ROADGUARD_INCIDENT_COUNTER', '.incident_counter')
    with open(counter_path, 'w') as f:
        f.write('15')
    from core.models import generate_incident_id
    next_id = generate_incident_id()
    assert next_id == '000016'
    next_id2 = generate_incident_id()
    assert next_id2 == '000017'


def test_save_creates_correct_dir_and_triggers_cleanup(tmp_path):
    import cv2
    saver = _make_saver(tmp_path, max_saved=10)
    saver._save_dir.mkdir(parents=True, exist_ok=True)
    _make_dirs(saver._save_dir, range(1, 11))
    counter_path = os.environ.get('ROADGUARD_INCIDENT_COUNTER', '.incident_counter')
    with open(counter_path, 'w') as f:
        f.write('10')
    from core.models import Incident, IncidentType
    inc = Incident(incident_type=IncidentType.COLLISION, score=100.0)
    assert inc.incident_id == '000011'
    saver.save(inc, BLACK_FRAME, [])
    remaining = _listing(saver._save_dir)
    assert '000001' not in remaining
    assert len(remaining) == 10
    assert '000011' in remaining
    assert '000002' in remaining
