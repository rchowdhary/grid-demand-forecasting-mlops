"""Deterministic, offline historical plan for EIA-930 PJM demand labels.

The plan describes expected UTC labels, not observed data or authorization.
No project imports, network access, credentials, or filesystem writes.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json

PLAN_VERSION = 'eia-pjm-historical-plan-v1'
MAX_WINDOW = timedelta(days=7)
HOUR = timedelta(hours=1)


def _utc(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=timezone.utc)


_PARTITIONS = (
    ('warmup', 'WARMUP', _utc(2021, 12, 1), _utc(2022, 1, 1)),
    ('training', 'TRAIN', _utc(2022, 1, 1), _utc(2024, 1, 1)),
    ('validation', 'VALIDATION', _utc(2024, 1, 1), _utc(2025, 1, 1)),
    ('held_out', 'HELDOUT', _utc(2025, 1, 1), _utc(2026, 1, 1)),
)


def _stamp(value: datetime) -> str:
    return value.isoformat().replace('+00:00', 'Z')


@dataclass(frozen=True, slots=True)
class PlannedWindow:
    window_id: str
    partition: str
    start_utc: datetime
    end_exclusive_utc: datetime

    def __post_init__(self) -> None:
        for value in (self.start_utc, self.end_exclusive_utc):
            if (not isinstance(value, datetime) or value.tzinfo is not timezone.utc
                    or value.minute or value.second or value.microsecond):
                raise ValueError('window requires canonical UTC hours')
        if not HOUR <= self.end_exclusive_utc - self.start_utc <= MAX_WINDOW:
            raise ValueError('window requires 1 to 168 hourly labels')
        prefixes = {partition: prefix for partition, prefix, _, _ in _PARTITIONS}
        if type(self.partition) is not str or self.partition not in prefixes:
            raise ValueError('invalid partition')
        prefix = prefixes[self.partition] + '-'
        if type(self.window_id) is not str or not self.window_id.startswith(prefix):
            raise ValueError('invalid window identity')
        suffix = self.window_id[len(prefix):]
        if len(suffix) != 3 or not suffix.isascii() or not suffix.isdecimal() or suffix == '000':
            raise ValueError('invalid window identity')
        _, _, start, end = next(p for p in _PARTITIONS if p[0] == self.partition)
        if not start <= self.start_utc < self.end_exclusive_utc <= end:
            raise ValueError('window crosses partition boundary')

    @property
    def expected_hours(self) -> int:
        return (self.end_exclusive_utc - self.start_utc) // HOUR

    def as_dict(self) -> dict:
        return {'window_id': self.window_id, 'partition': self.partition,
                'start_utc': _stamp(self.start_utc),
                'end_exclusive_utc': _stamp(self.end_exclusive_utc),
                'expected_hours': self.expected_hours}


def build_plan() -> tuple[PlannedWindow, ...]:
    """Generate the exact approved historical scope; no custom scope accepted."""
    windows = []
    for partition, prefix, start, end in _PARTITIONS:
        cursor = start
        index = 1
        while cursor < end:
            next_cursor = min(cursor + MAX_WINDOW, end)
            windows.append(PlannedWindow(f'{prefix}-{index:03d}', partition,
                                         cursor, next_cursor))
            cursor = next_cursor
            index += 1
    return tuple(windows)


def validate_plan(plan: tuple[PlannedWindow, ...]) -> None:
    """Require exact ordered plan, including identifiers, scope and boundaries."""
    if type(plan) is not tuple or any(type(w) is not PlannedWindow for w in plan):
        raise ValueError('invalid plan type')
    if plan != build_plan():
        raise ValueError('plan differs from approved historical scope')


def plan_bytes(plan: tuple[PlannedWindow, ...]) -> bytes:
    validate_plan(plan)
    payload = {'plan_version': PLAN_VERSION, 'source': 'EIA/EIA-930',
               'respondent': 'PJM', 'measurement_type': 'D', 'frequency': 'hourly',
               'window_count': len(plan),
               'expected_hours': sum(w.expected_hours for w in plan),
               'windows': [w.as_dict() for w in plan]}
    return json.dumps(payload, sort_keys=True, ensure_ascii=True,
                      allow_nan=False, separators=(',', ':')).encode('ascii')


def plan_sha256(plan: tuple[PlannedWindow, ...]) -> str:
    return sha256(plan_bytes(plan)).hexdigest()
