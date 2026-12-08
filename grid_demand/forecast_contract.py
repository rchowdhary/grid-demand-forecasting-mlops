"""Leakage-safe daily UTC forecast plans for synthetic PJM demand records.

All timestamps are canonical, UTC-aware *hour-ending* datetimes. A target
ending at T+h represents the half-open interval [T+h-1 hour, T+h). No EIA
API parsing, historical publication-time reconstruction, or ML occurs here.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum

_HOUR = timedelta(hours=1)
_HORIZONS = range(1, 25)
DEFAULT_LAG_HOURS = (48, 168)


class EvaluationPartition(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass(frozen=True)
class RequiredFeature:
    horizon: int
    lag_hours: int
    source_hour_utc: datetime


@dataclass(frozen=True)
class ForecastPlan:
    origin_utc: datetime
    source_cutoff_utc: datetime
    target_hours_utc: tuple[datetime, ...]
    required_features: tuple[RequiredFeature, ...]
    lag_hours: tuple[int, ...]
    partition: EvaluationPartition | None


def _is_utc_hour(value: object) -> bool:
    """Mirror the canonical timestamp policy in grid_demand.validation."""
    return (
        isinstance(value, datetime)
        and value.tzinfo == timezone.utc
        and value.minute == 0
        and value.second == 0
        and value.microsecond == 0
    )


def _partition_for_targets(target_hours: tuple[datetime, ...]) -> EvaluationPartition | None:
    """Assign by entire target *intervals*, not their hour-ending dates.

    For example, an hour ending at 2024-01-01 00:00 UTC covers the final
    interval of 2023 and belongs to the 2022-2023 training partition.
    """
    windows = (
        (EvaluationPartition.TRAIN, datetime(2022, 1, 1, tzinfo=timezone.utc),
         datetime(2024, 1, 1, tzinfo=timezone.utc)),
        (EvaluationPartition.VALIDATION, datetime(2024, 1, 1, tzinfo=timezone.utc),
         datetime(2025, 1, 1, tzinfo=timezone.utc)),
        (EvaluationPartition.TEST, datetime(2025, 1, 1, tzinfo=timezone.utc),
         datetime(2026, 1, 1, tzinfo=timezone.utc)),
    )
    for partition, start, end in windows:
        if all(start <= hour_end - _HOUR and hour_end <= end for hour_end in target_hours):
            return partition
    return None


def build_forecast_plan(
    origin_utc: datetime,
    *,
    lag_hours: Sequence[int] = DEFAULT_LAG_HOURS,
) -> ForecastPlan:
    """Construct the T+1..T+24 target and eligible historical lag schedule.

    The latest allowed measurement ends at T-24 hours. All 24 horizons must
    have lag timestamps at or before that cutoff; a 24-hour lag is unsafe.
    """
    if not _is_utc_hour(origin_utc) or origin_utc.hour != 0:
        raise ValueError("forecast origin must be a canonical UTC midnight hour")
    if isinstance(lag_hours, (str, bytes)) or not isinstance(lag_hours, Sequence):
        raise TypeError("lag_hours must be a sequence of integer hour offsets")
    lags = tuple(lag_hours)
    if not lags:
        raise ValueError("at least one lag is required")
    if any(isinstance(lag, bool) or not isinstance(lag, int) for lag in lags):
        raise TypeError("every lag must be an integer (not boolean)")
    if len(set(lags)) != len(lags):
        raise ValueError("lag_hours must not contain duplicates")
    if any(lag < 48 for lag in lags):
        raise ValueError("lags shorter than 48 hours violate the T-24 feature cutoff")

    targets = tuple(origin_utc + horizon * _HOUR for horizon in _HORIZONS)
    cutoff = origin_utc - timedelta(hours=24)
    features = tuple(
        RequiredFeature(horizon, lag, target - timedelta(hours=lag))
        for horizon, target in enumerate(targets, start=1)
        for lag in lags
    )
    if any(feature.source_hour_utc > cutoff for feature in features):
        raise ValueError("required feature is later than the source cutoff")
    return ForecastPlan(
        origin_utc=origin_utc,
        source_cutoff_utc=cutoff,
        target_hours_utc=targets,
        required_features=features,
        lag_hours=lags,
        partition=_partition_for_targets(targets),
    )
