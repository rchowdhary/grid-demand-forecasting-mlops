"""Synthetic tests for UTC hour-ending forecast time boundaries."""

from datetime import datetime, timedelta, timezone

import pytest

from grid_demand.forecast_contract import (
    EvaluationPartition,
    build_forecast_plan,
)

UTC = timezone.utc


def utc(year, month, day, hour=0):
    return datetime(year, month, day, hour, tzinfo=UTC)


def test_24_target_hours_and_inclusive_hour_ending_boundary():
    origin = utc(2024, 6, 15)
    plan = build_forecast_plan(origin)
    assert len(plan.target_hours_utc) == 24
    assert plan.target_hours_utc[0] == origin + timedelta(hours=1)
    assert plan.target_hours_utc[-1] == origin + timedelta(hours=24)
    assert len(set(plan.target_hours_utc)) == 24
    assert plan.source_cutoff_utc == origin - timedelta(hours=24)
    assert plan.lag_hours == (48, 168)
    assert plan.partition is EvaluationPartition.VALIDATION


def test_every_default_lag_is_at_or_before_cutoff():
    origin = utc(2024, 7, 15)
    plan = build_forecast_plan(origin)
    assert len(plan.required_features) == 48
    assert all(feature.source_hour_utc <= plan.source_cutoff_utc
               for feature in plan.required_features)
    assert all(feature.source_hour_utc == origin + timedelta(hours=feature.horizon - feature.lag_hours)
               for feature in plan.required_features)
    assert max(f.source_hour_utc for f in plan.required_features) == plan.source_cutoff_utc


@pytest.mark.parametrize("lag", [1, 23, 24, 47, 0, -5])
def test_insufficient_lag_rejected(lag):
    with pytest.raises(ValueError, match="cutoff"):
        build_forecast_plan(utc(2024, 7, 15), lag_hours=[lag])


@pytest.mark.parametrize("lags", [[48, 48], [], [168, 48, 168]])
def test_empty_or_duplicate_lags_rejected(lags):
    with pytest.raises(ValueError):
        build_forecast_plan(utc(2024, 7, 15), lag_hours=lags)


@pytest.mark.parametrize("lags", [[True], [48, 3.5], ["48"], [None]])
def test_nonnumeric_integer_or_boolean_lag_rejected(lags):
    with pytest.raises(TypeError):
        build_forecast_plan(utc(2024, 7, 15), lag_hours=lags)


@pytest.mark.parametrize("lags", ["48", 48])
def test_non_sequence_lags_rejected(lags):
    with pytest.raises(TypeError):
        build_forecast_plan(utc(2024, 7, 15), lag_hours=lags)


@pytest.mark.parametrize("origin", [
    datetime(2024, 1, 1, 0),  # naive
    utc(2024, 1, 1, 1),      # not daily midnight
    utc(2024, 1, 1) + timedelta(seconds=1),
    "2024-01-01T00:00:00Z",
])
def test_invalid_origins_rejected(origin):
    with pytest.raises(ValueError, match="UTC midnight"):
        build_forecast_plan(origin)


@pytest.mark.parametrize("origin, expected_partition", [
    (utc(2022, 1, 1), EvaluationPartition.TRAIN),
    (utc(2023, 12, 31), EvaluationPartition.TRAIN),
    (utc(2024, 1, 1), EvaluationPartition.VALIDATION),
    (utc(2024, 12, 31), EvaluationPartition.VALIDATION),
    (utc(2025, 1, 1), EvaluationPartition.TEST),
    (utc(2025, 12, 31), EvaluationPartition.TEST),
    (utc(2021, 12, 31), None),
    (utc(2026, 1, 1), None),
])
def test_entire_target_interval_partition(origin, expected_partition):
    assert build_forecast_plan(origin).partition is expected_partition


def test_last_hour_ending_on_jan_first_belongs_to_previous_year():
    plan = build_forecast_plan(utc(2023, 12, 31))
    assert plan.target_hours_utc[-1] == utc(2024, 1, 1)
    assert plan.partition is EvaluationPartition.TRAIN


@pytest.mark.parametrize("origin", [utc(2024, 3, 10), utc(2024, 11, 3)])
def test_dst_transition_days_preserve_24_utc_target_intervals(origin):
    plan = build_forecast_plan(origin)
    assert len(plan.target_hours_utc) == 24
    assert all(b - a == timedelta(hours=1)
               for a, b in zip(plan.target_hours_utc, plan.target_hours_utc[1:]))


def test_valid_custom_192_hour_lag_is_allowed_without_leakage():
    plan = build_forecast_plan(utc(2025, 7, 15), lag_hours=(192,))
    assert len(plan.required_features) == 24
    assert all(f.source_hour_utc <= plan.source_cutoff_utc for f in plan.required_features)
