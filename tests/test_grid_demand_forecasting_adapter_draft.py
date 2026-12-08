"""WP-03.2B.2B synthetic-only REVIEW TESTS; not yet executed.

All rows are fabricated in memory. No fixture reads or writes files.
Requires forecasting_core.py from accepted B.1 draft and the existing
forecast_contract.py implementation. No genuine data or model fitting.
"""

from datetime import datetime, timedelta, timezone
import json
from math import isfinite

import pytest

from grid_demand.forecasting_adapter import (
    FEATURE_RECORD_FIELDS,
    FeatureAdapterError,
    adapt_canonical_feature_lines,
    adapt_feature_partition,
    adapt_feature_record,
    decode_canonical_feature_line,
)
from grid_demand.forecasting_core import model_matrix, predict_baseline


def synthetic_row(origin: datetime, horizon: int, *, stage: str = "validation") -> dict:
    target = origin + timedelta(hours=horizon)
    stamp = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "forecast_partition": stage,
        "origin_utc": stamp(origin),
        "target_period_utc": stamp(target),
        "lag_48_mwh": float(1200 + horizon),
        "lag_168_mwh": float(1300 + horizon),
        "horizon": horizon,
        "target_hour_utc": target.hour,
        "target_weekday_utc": target.weekday(),
        "target_month_utc": target.month,
    }


def synthetic_origin(day: int = 1, *, stage: str = "validation") -> list[dict]:
    origin = datetime(2024, 6, day, tzinfo=timezone.utc)
    return [synthetic_row(origin, h, stage=stage) for h in range(1, 25)]


def canonical_line(row: dict) -> bytes:
    return json.dumps(
        row, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii") + b"\n"


def test_exact_feature_record_schema_and_separate_identity():
    row = synthetic_origin()[0]
    assert set(row) == FEATURE_RECORD_FIELDS
    adapted = adapt_feature_record(row, stage="validation")
    assert adapted.identity.forecast_partition == "validation"
    assert adapted.identity.horizon == 1
    assert set(adapted.features.__dataclass_fields__) == (
        set(row) - {"forecast_partition", "origin_utc", "target_period_utc"}
    )
    assert not hasattr(adapted.features, "target_period_utc")
    assert not hasattr(adapted.features, "forecast_partition")


@pytest.mark.parametrize(
    "prohibited",
    ["target_mwh", "potentially_scorable", "exclusion_reason", "lineage"],
)
def test_target_quality_and_lineage_fields_cannot_enter_feature_record(prohibited):
    row = synthetic_origin()[0]
    with pytest.raises(FeatureAdapterError, match="fields mismatch"):
        adapt_feature_record({**row, prohibited: 123}, stage="validation")


def test_missing_or_unknown_feature_rejected():
    row = synthetic_origin()[0]
    missing = dict(row)
    del missing["lag_48_mwh"]
    with pytest.raises(FeatureAdapterError, match="fields mismatch"):
        adapt_feature_record(missing, stage="validation")
    with pytest.raises(FeatureAdapterError, match="fields mismatch"):
        adapt_feature_record({**row, "mystery": 1}, stage="validation")


@pytest.mark.parametrize("bad", [0, -1, True, "900", None, float("nan"), float("inf")])
def test_invalid_lags_fail_closed(bad):
    row = synthetic_origin()[0]
    with pytest.raises(FeatureAdapterError):
        adapt_feature_record({**row, "lag_48_mwh": bad}, stage="validation")


@pytest.mark.parametrize("field,bad", [
    ("horizon", True), ("horizon", 0), ("horizon", 25),
    ("target_hour_utc", 24), ("target_hour_utc", 1.0),
    ("target_weekday_utc", True), ("target_weekday_utc", 7),
    ("target_month_utc", 0), ("target_month_utc", 13),
])
def test_invalid_integer_field_types_and_bounds(field, bad):
    row = synthetic_origin()[0]
    with pytest.raises(FeatureAdapterError):
        adapt_feature_record({**row, field: bad}, stage="validation")


def test_calendar_mismatch_and_timestamp_schedule_rejected():
    row = synthetic_origin()[0]
    with pytest.raises(FeatureAdapterError, match="calendar"):
        adapt_feature_record({**row, "target_weekday_utc": 0 if row["target_weekday_utc"] != 0 else 1}, stage="validation")
    with pytest.raises(FeatureAdapterError, match="horizon schedule"):
        adapt_feature_record({**row, "target_period_utc": "2024-06-01T03:00:00Z"}, stage="validation")


@pytest.mark.parametrize("value", [
    "2024-06-01T00:00:00+00:00", "2024-06-01 00:00:00Z",
    "2024-06-01T01:30:00Z", "2024-6-1T00:00:00Z",
    "2024-06-01T00:00:00", "2024-02-30T00:00:00Z",
])
def test_origin_timestamp_must_be_canonical_utc_hour(value):
    row = synthetic_origin()[0]
    with pytest.raises(FeatureAdapterError):
        adapt_feature_record({**row, "origin_utc": value}, stage="validation")


def test_utc_midnight_origin_enforced():
    row = synthetic_origin()[0]
    with pytest.raises(FeatureAdapterError, match="UTC midnight"):
        adapt_feature_record({**row, "origin_utc": "2024-06-01T01:00:00Z"}, stage="validation")


def test_train_validation_partition_and_heldout_gate():
    row = synthetic_origin()[0]
    with pytest.raises(FeatureAdapterError, match="feature stages are authorized"):
        adapt_feature_record(row, stage="test")
    with pytest.raises(FeatureAdapterError, match="forecast_partition"):
        adapt_feature_record(row, stage="train")
    with pytest.raises(FeatureAdapterError, match="authorized development stage"):
        adapt_feature_record({**row, "forecast_partition": "train"}, stage="train")


def test_hour_ending_year_boundary_remains_in_previous_partition():
    origin = datetime(2024, 12, 31, tzinfo=timezone.utc)
    rows = [synthetic_row(origin, h) for h in range(1, 25)]
    assert rows[-1]["target_period_utc"] == "2025-01-01T00:00:00Z"
    adapted = adapt_feature_partition(rows, stage="validation")
    assert len(adapted) == 1
    assert adapted[0].batch.rows[-1].horizon == 24


def test_complete_two_origin_partition_retains_only_normalized_inputs():
    rows = synthetic_origin(1) + synthetic_origin(3)  # valid origin gap
    batches = adapt_feature_partition(rows, stage="validation")
    assert len(batches) == 2
    assert all(len(r.batch.rows) == 24 for r in batches)
    matrix = model_matrix(batches[0].batch)
    assert len(matrix) == 24 and len(matrix[0]) == 7
    assert all(isfinite(x) for vector in matrix for x in vector)
    baseline = predict_baseline(batches[0].batch, lag_hours=168)
    assert [p.predicted_mwh for p in baseline] == [1300.0 + h for h in range(1, 25)]


@pytest.mark.parametrize("mutator", [
    lambda rows: rows[:-1],
    lambda rows: rows[:10] + [rows[9]] + rows[10:],
    lambda rows: rows[:1] + rows[2:3] + rows[1:2] + rows[3:],
    lambda rows: rows[1:],
])
def test_incomplete_duplicate_or_out_of_order_horizons_fail(mutator):
    with pytest.raises(FeatureAdapterError):
        adapt_feature_partition(mutator(synthetic_origin()), stage="validation")


def test_origin_groups_must_be_strictly_chronological():
    rows = synthetic_origin(2) + synthetic_origin(1)
    with pytest.raises(FeatureAdapterError, match="chronological"):
        adapt_feature_partition(rows, stage="validation")


def test_empty_partition_fails_closed():
    with pytest.raises(FeatureAdapterError, match="empty"):
        adapt_feature_partition([], stage="validation")


def test_exact_canonical_line_and_full_synthetic_partition():
    rows = synthetic_origin()
    lines = [canonical_line(row) for row in rows]
    assert decode_canonical_feature_line(lines[0]) == rows[0]
    batches = adapt_canonical_feature_lines(lines, stage="validation")
    assert len(batches) == 1 and len(batches[0].batch.rows) == 24


@pytest.mark.parametrize("tamper", [
    lambda b: b[:-1],                       # missing LF
    lambda b: b[:-1] + b"\r\n",            # CRLF not emitted by accepted writer
    lambda b: b" " + b,                     # leading noncanonical space
    lambda b: b.replace(b'":', b'" :', 1),  # formatting difference
    lambda b: b"\n",                       # empty payload
])
def test_noncanonical_line_fails_closed(tamper):
    with pytest.raises(FeatureAdapterError):
        decode_canonical_feature_line(tamper(canonical_line(synthetic_origin()[0])))


def test_json_duplicate_keys_and_nonstandard_constants_rejected():
    line = canonical_line(synthetic_origin()[0])
    duplicate = line[:-2] + b',"lag_48_mwh":1}\n'
    with pytest.raises(FeatureAdapterError):
        decode_canonical_feature_line(duplicate)
    with pytest.raises(FeatureAdapterError):
        decode_canonical_feature_line(b'{"lag_48_mwh":NaN}\n')


def test_nonobject_and_oversize_line_rejected():
    with pytest.raises(FeatureAdapterError):
        decode_canonical_feature_line(b'[]\n')
    with pytest.raises(FeatureAdapterError):
        decode_canonical_feature_line(b'a' * 65537 + b'\n')


def test_adapted_record_contains_no_scoring_evidence():
    assert not hasattr(adapt_feature_record(synthetic_origin()[0], stage="validation"), "target_mwh")
    assert not hasattr(adapt_feature_record(synthetic_origin()[0], stage="validation"), "potentially_scorable")


def test_valid_training_stage_synthetic_record():
    origin = datetime(2023, 7, 1, tzinfo=timezone.utc)
    row = synthetic_row(origin, 1, stage="train")
    result = adapt_feature_record(row, stage="train")
    assert result.identity.forecast_partition == "train"
    assert result.features.horizon == 1


def test_non_string_mapping_key_rejected_cleanly():
    row = synthetic_origin()[0]
    with pytest.raises(FeatureAdapterError, match="keys must be strings"):
        adapt_feature_record({**row, 7: 42}, stage="validation")


def test_missing_middle_horizon_cannot_be_hidden_by_next_origin():
    rows = synthetic_origin(1)[:-1] + synthetic_origin(2)
    with pytest.raises(FeatureAdapterError, match="incomplete"):
        adapt_feature_partition(rows, stage="validation")
