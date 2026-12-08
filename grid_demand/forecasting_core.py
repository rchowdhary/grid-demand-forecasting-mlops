"""WP-03.2B.1 REVIEW DRAFT: pure forecasting contract and two baselines.

This module intentionally does NOT open the genuine dataset, fit a model,
perform evaluation, access held-out data, or create artifacts.

The incoming JSONL serialization has NOT been inspected. Callers must build
an exact six-key normalized mapping after an independently reviewed adapter
has established source types and calendar conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import cos, isfinite, pi, sin
from numbers import Real
from typing import Mapping

from .forecast_contract import build_forecast_plan


SOURCE_MODEL_INPUT_ALLOWLIST: tuple[str, ...] = (
    "lag_48_mwh",
    "lag_168_mwh",
    "horizon",
    "target_hour_utc",
    "target_weekday_utc",
    "target_month_utc",
)

# Explicitly prohibited as model features, even if present in raw records.
PROHIBITED_MODEL_INPUTS: frozenset[str] = frozenset(
    {
        "forecast_partition",
        "origin_utc",
        "target_period_utc",
        "target_mwh",
        "potentially_scorable",
        "exclusion_reason",
        "lineage",
    }
)

# Intentionally omits target_hour_utc: for a UTC-midnight origin,
# the hour-ending UTC hour is exactly horizon % 24.
MODEL_VECTOR_COLUMNS: tuple[str, ...] = (
    "lag_48_mwh",
    "lag_168_mwh",
    "horizon",
    "target_weekday_sin",
    "target_weekday_cos",
    "target_month_sin",
    "target_month_cos",
)


def _finite_real(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field} must be a finite real number, not boolean")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field} cannot be converted to finite float") from exc
    if not isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def _bounded_int(value: object, *, field: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{field} must be an integer in [{low}, {high}]")
    return value


@dataclass(frozen=True)
class NormalizedForecastFeatures:
    """Exactly the six approved input fields after schema-aware normalization.

    Calendar convention for this INTERNAL type: Python weekday Monday=0,
    UTC hour 0..23, month 1..12. This is NOT yet a claim about JSONL types.
    """

    lag_48_mwh: float
    lag_168_mwh: float
    horizon: int
    target_hour_utc: int
    target_weekday_utc: int
    target_month_utc: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "lag_48_mwh", _finite_real(self.lag_48_mwh, field="lag_48_mwh")
        )
        object.__setattr__(
            self, "lag_168_mwh", _finite_real(self.lag_168_mwh, field="lag_168_mwh")
        )
        _bounded_int(self.horizon, field="horizon", low=1, high=24)
        _bounded_int(self.target_hour_utc, field="target_hour_utc", low=0, high=23)
        _bounded_int(self.target_weekday_utc, field="target_weekday_utc", low=0, high=6)
        _bounded_int(self.target_month_utc, field="target_month_utc", low=1, high=12)


def from_normalized_allowlist(
    values: Mapping[str, object],
) -> NormalizedForecastFeatures:
    """Fail closed on extra keys; never silently accept target/scoring fields.

    Caller MUST first normalize and separate transport identity metadata.
    This is deliberately NOT a raw-JSONL record parser.
    """
    if not isinstance(values, Mapping):
        raise TypeError("normalized input must be a mapping")
    expected = set(SOURCE_MODEL_INPUT_ALLOWLIST)
    actual = set(values)
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise ValueError(f"model allowlist mismatch: missing={missing}, extra={unexpected}")
    return NormalizedForecastFeatures(**{key: values[key] for key in SOURCE_MODEL_INPUT_ALLOWLIST})


@dataclass(frozen=True)
class OriginFeatureBatch:
    """24 prediction inputs for one canonical origin; origin is routing only."""

    origin_utc: datetime
    rows: tuple[NormalizedForecastFeatures, ...]

    def __post_init__(self) -> None:
        plan = build_forecast_plan(self.origin_utc)
        if len(self.rows) != 24:
            raise ValueError("an issuance-eligible forecast requires 24 horizon rows")
        for horizon, (row, target) in enumerate(
            zip(self.rows, plan.target_hours_utc, strict=True), start=1
        ):
            if not isinstance(row, NormalizedForecastFeatures):
                raise TypeError("every row must be a NormalizedForecastFeatures")
            if row.horizon != horizon:
                raise ValueError("horizon rows must be ordered exactly 1..24")
            if (
                row.target_hour_utc != target.hour
                or row.target_weekday_utc != target.weekday()
                or row.target_month_utc != target.month
            ):
                raise ValueError("normalized calendar does not match canonical target")
        if plan.partition is None:
            raise ValueError("origin must belong to the accepted forecast partitions")


def model_vector(row: NormalizedForecastFeatures) -> tuple[float, ...]:
    """Return deterministic, non-fitted model features without target evidence."""
    if not isinstance(row, NormalizedForecastFeatures):
        raise TypeError("expected normalized forecast features")
    weekday_angle = 2 * pi * row.target_weekday_utc / 7
    month_angle = 2 * pi * (row.target_month_utc - 1) / 12
    return (
        row.lag_48_mwh,
        row.lag_168_mwh,
        float(row.horizon),
        sin(weekday_angle),
        cos(weekday_angle),
        sin(month_angle),
        cos(month_angle),
    )


def model_matrix(batch: OriginFeatureBatch) -> tuple[tuple[float, ...], ...]:
    """No target values, scoring masks, origins, or lineage enter the matrix."""
    if not isinstance(batch, OriginFeatureBatch):
        raise TypeError("expected OriginFeatureBatch")
    return tuple(model_vector(row) for row in batch.rows)


@dataclass(frozen=True)
class ForecastPrediction:
    origin_utc: datetime
    horizon: int
    predicted_mwh: float

    def __post_init__(self) -> None:
        _bounded_int(self.horizon, field="horizon", low=1, high=24)
        object.__setattr__(
            self, "predicted_mwh", _finite_real(self.predicted_mwh, field="predicted_mwh")
        )


def predict_baseline(
    batch: OriginFeatureBatch, *, lag_hours: int
) -> tuple[ForecastPrediction, ...]:
    """Predict all 24 horizons using B0 (168h) or B1 (48h) lag."""
    if not isinstance(batch, OriginFeatureBatch):
        raise TypeError("expected OriginFeatureBatch")
    if type(lag_hours) is not int or lag_hours not in (48, 168):
        raise ValueError("baseline lag must be 48 or 168 hours")
    attr = "lag_48_mwh" if lag_hours == 48 else "lag_168_mwh"
    return tuple(
        ForecastPrediction(batch.origin_utc, row.horizon, getattr(row, attr))
        for row in batch.rows
    )
