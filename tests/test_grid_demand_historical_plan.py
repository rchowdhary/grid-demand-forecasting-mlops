from collections import Counter
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json

import pytest

from grid_demand.historical_plan import (
    PlannedWindow, build_plan, validate_plan, plan_bytes, plan_sha256,
)


def utc(y, m, d):
    return datetime(y, m, d, tzinfo=timezone.utc)


def test_plan_totals():
    plan = build_plan()
    assert len(plan) == 216
    assert sum(w.expected_hours for w in plan) == 35808
    assert len({w.window_id for w in plan}) == 216
    assert Counter(w.expected_hours for w in plan) == {168: 212, 72: 1, 48: 2, 24: 1}


@pytest.mark.parametrize('partition,n,h,start,end,tail', [
    ('warmup', 5, 744, utc(2021,12,1), utc(2022,1,1), 72),
    ('training', 105, 17520, utc(2022,1,1), utc(2024,1,1), 48),
    ('validation', 53, 8784, utc(2024,1,1), utc(2025,1,1), 48),
    ('held_out', 53, 8760, utc(2025,1,1), utc(2026,1,1), 24),
])
def test_partitions(partition,n,h,start,end,tail):
    group = [w for w in build_plan() if w.partition == partition]
    assert len(group) == n
    assert sum(w.expected_hours for w in group) == h
    assert group[0].start_utc == start
    assert group[-1].end_exclusive_utc == end
    assert group[-1].expected_hours == tail
    assert all(w.expected_hours == 168 for w in group[:-1])


def test_contiguous_exact_labels():
    plan = build_plan()
    assert all(a.end_exclusive_utc == b.start_utc for a,b in zip(plan,plan[1:]))
    labels = [w.start_utc + timedelta(hours=i) for w in plan for i in range(w.expected_hours)]
    assert len(labels) == len(set(labels)) == 35808
    assert labels[0] == utc(2021,12,1)
    assert labels[-1] == utc(2026,1,1) - timedelta(hours=1)
    assert utc(2024,2,29) in labels


def test_pilot():
    assert build_plan()[0].as_dict() == {
        'window_id': 'WARMUP-001', 'partition': 'warmup',
        'start_utc': '2021-12-01T00:00:00Z',
        'end_exclusive_utc': '2021-12-08T00:00:00Z', 'expected_hours': 168}


def test_deterministic_encoding_and_digest():
    a,b = build_plan(),build_plan()
    validate_plan(a)
    assert a == b and plan_bytes(a) == plan_bytes(b)
    assert plan_sha256(a) == plan_sha256(b) == sha256(plan_bytes(a)).hexdigest()
    value = json.loads(plan_bytes(a))
    assert value['window_count'] == 216 and value['expected_hours'] == 35808
    assert value['respondent'] == 'PJM' and value['measurement_type'] == 'D'
    assert value['windows'][0] == a[0].as_dict()


@pytest.mark.parametrize('mutate', [
    lambda p: p[1:], lambda p: p + (p[-1],), lambda p: p[::-1],
    lambda p: (replace(p[0], window_id='WARMUP-999'),) + p[1:],
    lambda p: (replace(p[0], end_exclusive_utc=p[0].end_exclusive_utc-timedelta(hours=1)),)+p[1:],
    lambda p: list(p),
])
def test_changed_plan_refused(mutate):
    modified = mutate(build_plan())
    with pytest.raises(ValueError): validate_plan(modified)
    with pytest.raises(ValueError): plan_sha256(modified)


@pytest.mark.parametrize('changes', [
    {'start_utc': datetime(2021,12,1)},
    {'start_utc': utc(2021,12,1)+timedelta(minutes=1)},
    {'end_exclusive_utc': utc(2021,12,1)},
    {'end_exclusive_utc': utc(2021,12,9)},
    {'start_utc': utc(2021,11,30)},
    {'window_id': 'WARMUP-000'},
    {'window_id': 'WARMUP-１２３'},
    {'partition': 'other'},
])
def test_invalid_window_refused(changes):
    with pytest.raises(ValueError): replace(build_plan()[0], **changes)


def test_immutable_window_and_detached_dictionary():
    first = build_plan()[0]
    with pytest.raises(FrozenInstanceError): first.window_id = 'changed'
    exported = first.as_dict()
    exported['window_id'] = 'changed'
    assert first.window_id == 'WARMUP-001'
