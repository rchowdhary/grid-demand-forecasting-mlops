"""DRAFT synthetic-only tests; NOT executed under WP-03.2B.1."""

from datetime import datetime, timedelta, timezone
from math import isfinite

import pytest

from grid_demand.forecasting_core import (
    MODEL_VECTOR_COLUMNS,
    OriginFeatureBatch,
    NormalizedForecastFeatures,
    from_normalized_allowlist,
    model_matrix,
    predict_baseline,
)


def synthetic_batch() -> OriginFeatureBatch:
    origin = datetime(2024, 6, 1, tzinfo=timezone.utc)
    rows = []
    for horizon in range(1, 25):
        target = origin + timedelta(hours=horizon)
        rows.append(
            NormalizedForecastFeatures(
                lag_48_mwh=float(1000 + horizon),
                lag_168_mwh=float(1100 + horizon),
                horizon=horizon,
                target_hour_utc=target.hour,
                target_weekday_utc=target.weekday(),
                target_month_utc=target.month,
            )
        )
    return OriginFeatureBatch(origin, tuple(rows))


def test_complete_24_horizon_baselines():
    batch = synthetic_batch()
    weekly = predict_baseline(batch, lag_hours=168)
    two_day = predict_baseline(batch, lag_hours=48)
    assert [p.horizon for p in weekly] == list(range(1, 25))
    assert [p.predicted_mwh for p in weekly] == [1100.0 + h for h in range(1, 25)]
    assert [p.predicted_mwh for p in two_day] == [1000.0 + h for h in range(1, 25)]


def test_normalized_allowlist_excludes_future_target_or_scoring_fields():
    item = synthetic_batch().rows[0]
    fields = {field: getattr(item, field) for field in item.__dataclass_fields__}
    assert from_normalized_allowlist(fields) == item
    for forbidden in ("target_mwh", "potentially_scorable", "lineage", "origin_utc"):
        with pytest.raises(ValueError, match="extra"):
            from_normalized_allowlist({**fields, forbidden: 0})


def test_missing_feature_fails_closed():
    item = synthetic_batch().rows[0]
    fields = {field: getattr(item, field) for field in item.__dataclass_fields__}
    del fields["lag_48_mwh"]
    with pytest.raises(ValueError, match="missing"):
        from_normalized_allowlist(fields)


def test_nan_and_boolean_numerical_lags_rejected():
    item = synthetic_batch().rows[0]
    fields = {field: getattr(item, field) for field in item.__dataclass_fields__}
    with pytest.raises(ValueError):
        from_normalized_allowlist({**fields, "lag_48_mwh": float("nan")})
    with pytest.raises(TypeError):
        from_normalized_allowlist({**fields, "lag_48_mwh": True})


def test_horizon_and_calendar_tampering_rejected():
    batch = synthetic_batch()
    with pytest.raises(ValueError, match="24 horizon"):
        OriginFeatureBatch(batch.origin_utc, batch.rows[:-1])
    with pytest.raises(ValueError, match="normalized calendar"):
        changed = NormalizedForecastFeatures(
            lag_48_mwh=batch.rows[0].lag_48_mwh,
            lag_168_mwh=batch.rows[0].lag_168_mwh,
            horizon=1,
            target_hour_utc=23,
            target_weekday_utc=batch.rows[0].target_weekday_utc,
            target_month_utc=batch.rows[0].target_month_utc,
        )
        OriginFeatureBatch(batch.origin_utc, (changed, *batch.rows[1:]))


def test_model_matrix_contains_only_approved_derived_features():
    matrix = model_matrix(synthetic_batch())
    assert len(matrix) == 24
    assert len(MODEL_VECTOR_COLUMNS) == 7
    assert all(len(row) == 7 and all(isfinite(v) for v in row) for row in matrix)
    assert "target_hour_utc" not in MODEL_VECTOR_COLUMNS  # redundant with horizon


def test_baseline_rejects_unsupported_lag():
    with pytest.raises(ValueError):
        predict_baseline(synthetic_batch(), lag_hours=24)
