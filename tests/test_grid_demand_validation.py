"""Synthetic-only verification; contains no external data or credentials."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone

import pytest

from grid_demand.contracts import HourInterval, IssueCode
from grid_demand.validation import validate_hourly_window

UTC = timezone.utc
BASE = datetime(2024, 3, 9, tzinfo=UTC)


def record(hour, value=100_000, **overrides):
    row = {
        "period_utc": hour,
        "respondent": "PJM",
        "measurement_type": "D",
        "units": "megawatthours",
        "demand_mwh": value,
    }
    row.update(overrides)
    return row


def validate(rows, start=BASE, end=BASE):
    return validate_hourly_window(rows, start_utc=start, end_utc=end)


def codes(report):
    return [issue.code for issue in report.issues]


def test_complete_24_hour_window():
    rows = [record(BASE + timedelta(hours=i)) for i in range(24)]
    report = validate(rows, end=BASE + timedelta(hours=23))
    assert report.expected_hours == report.returned_records == 24
    assert report.unique_in_window_timestamps == 24
    assert len(report.valid_hours) == 24
    assert report.valid_measurement_coverage == 1.0
    assert not report.issues


def test_null_hour_is_distinct_from_missing_hour():
    report = validate([record(BASE, None)], end=BASE + timedelta(hours=1))
    assert report.null_hours == (BASE,)
    assert report.missing_hours == (BASE + timedelta(hours=1),)
    assert report.valid_hours == ()
    assert codes(report) == [IssueCode.NULL_MEASUREMENT, IssueCode.MISSING_TIMESTAMP]


@pytest.mark.parametrize(
    ("second_value", "expected_code"),
    [(100_000, IssueCode.DUPLICATE_IDENTICAL), (110_000, IssueCode.DUPLICATE_CONFLICTING)],
)
def test_duplicates_are_classified_and_never_silently_selected(second_value, expected_code):
    report = validate([record(BASE), record(BASE, second_value)])
    assert report.duplicate_hours == (BASE,)
    assert report.valid_hours == report.null_hours == report.missing_hours == ()
    assert report.unique_in_window_timestamps == 1
    assert codes(report) == [expected_code]


@pytest.mark.parametrize(
    ("value", "expected_code"),
    [
        (True, IssueCode.NONNUMERIC_MEASUREMENT),
        ("100000", IssueCode.NONNUMERIC_MEASUREMENT),
        (float("nan"), IssueCode.NONFINITE_MEASUREMENT),
        (float("inf"), IssueCode.NONFINITE_MEASUREMENT),
        (float("-inf"), IssueCode.NONFINITE_MEASUREMENT),
        (0, IssueCode.NONPOSITIVE_MEASUREMENT),
        (-3, IssueCode.NONPOSITIVE_MEASUREMENT),
    ],
)
def test_invalid_values_remain_distinct(value, expected_code):
    report = validate([record(BASE, value)])
    assert report.invalid_hours == (BASE,)
    assert codes(report) == [expected_code]


@pytest.mark.parametrize("field,bad_value", [
    ("respondent", "XYZ"),
    ("measurement_type", "G"),
    ("units", "MW"),
])
def test_metadata_mismatch_excludes_hour(field, bad_value):
    report = validate([record(BASE, **{field: bad_value})])
    assert report.invalid_hours == (BASE,)
    assert codes(report) == [IssueCode.METADATA_MISMATCH]


def test_missing_measurement_field_is_not_classified_as_source_null():
    row = record(BASE)
    del row["demand_mwh"]
    report = validate([row])
    assert report.null_hours == ()
    assert report.invalid_hours == (BASE,)
    assert codes(report) == [IssueCode.MISSING_MEASUREMENT_FIELD]


@pytest.mark.parametrize("timestamp", [
    datetime(2024, 3, 9),
    datetime(2024, 3, 9, 0, 30, tzinfo=UTC),
    "2024-03-09T00:00Z",
    datetime(2024, 3, 9, tzinfo=timezone(timedelta(hours=2))),
])
def test_noncanonical_timestamps_rejected(timestamp):
    report = validate([record(timestamp)])
    assert report.valid_hours == ()
    assert report.missing_hours == (BASE,)
    assert codes(report) == [IssueCode.INVALID_TIMESTAMP, IssueCode.MISSING_TIMESTAMP]


def test_non_mapping_record_is_rejected():
    report = validate(["not a mapping"])
    assert codes(report) == [IssueCode.INVALID_RECORD, IssueCode.MISSING_TIMESTAMP]


def test_out_of_window_hour_does_not_fill_expected_window():
    report = validate([record(BASE + timedelta(hours=1))])
    assert codes(report) == [IssueCode.OUT_OF_WINDOW, IssueCode.MISSING_TIMESTAMP]
    assert report.unique_in_window_timestamps == 0


def test_contiguous_missing_hours_reported_separately():
    report = validate([record(BASE)], end=BASE + timedelta(hours=3))
    assert report.missing_intervals == (HourInterval(BASE + timedelta(hours=1), BASE + timedelta(hours=3), 3),)
    assert len(report.missing_hours) == 3


def test_march_2024_22_hour_null_interval_is_exact():
    null_start = datetime(2024, 3, 10, 7, tzinfo=UTC)
    null_end = datetime(2024, 3, 11, 4, tzinfo=UTC)
    rows = [
        record(BASE + timedelta(hours=i), None if null_start <= BASE + timedelta(hours=i) <= null_end else 100_000)
        for i in range(72)
    ]
    report = validate(rows, end=BASE + timedelta(hours=71))
    assert report.expected_hours == report.returned_records == 72
    assert report.unique_in_window_timestamps == 72
    assert len(report.valid_hours) == 50
    assert len(report.null_hours) == 22
    assert report.missing_hours == report.duplicate_hours == report.invalid_hours == ()
    assert report.null_intervals == (HourInterval(null_start, null_end, 22),)
    assert codes(report).count(IssueCode.NULL_MEASUREMENT) == 22


def test_input_is_not_mutated():
    rows = [record(BASE), record(BASE + timedelta(hours=1), None)]
    original = deepcopy(rows)
    validate(rows, end=BASE + timedelta(hours=1))
    assert rows == original


@pytest.mark.parametrize("start,end", [
    (BASE + timedelta(hours=1), BASE),
    (BASE.replace(tzinfo=None), BASE),
    (BASE, BASE + timedelta(minutes=30)),
])
def test_bad_window_boundaries_fail_closed(start, end):
    with pytest.raises(ValueError):
        validate_hourly_window([], start_utc=start, end_utc=end)


def test_records_must_be_sequence():
    with pytest.raises(TypeError):
        validate_hourly_window(iter(()), start_utc=BASE, end_utc=BASE)
