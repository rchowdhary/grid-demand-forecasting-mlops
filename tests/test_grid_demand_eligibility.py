"""Synthetic tests for strict issuance eligibility and transparent target coverage."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from grid_demand.eligibility import assess_forecast_origin
from grid_demand.forecast_contract import build_forecast_plan
from grid_demand.validation import validate_hourly_window

UTC = timezone.utc
HOUR = timedelta(hours=1)


def utc(year, month, day, hour=0):
    return datetime(year, month, day, hour, tzinfo=UTC)


def make_report(start, end, *, null_hours=(), absent_hours=(), invalid_hours=(),
                duplicates=()):
    nulls = set(null_hours)
    absent = set(absent_hours)
    invalid = set(invalid_hours)
    duplicate = set(duplicates)
    records = []
    current = start
    while current <= end:
        if current not in absent:
            record = {
                "period_utc": current, "respondent": "PJM",
                "measurement_type": "D", "units": "megawatthours",
                "demand_mwh": None if current in nulls else (-1 if current in invalid else 90000),
            }
            records.append(record)
            if current in duplicate:
                records.append(record.copy())
        current += HOUR
    return validate_hourly_window(records, start_utc=start, end_utc=end)


def full_feature_report(plan):
    times = [f.source_hour_utc for f in plan.required_features]
    return make_report(min(times), max(times))


def full_target_report(plan):
    return make_report(plan.target_hours_utc[0], plan.target_hours_utc[-1])


def test_eligible_origin_all_lags_and_targets_valid():
    plan = build_forecast_plan(utc(2024, 7, 15))
    result = assess_forecast_origin(plan, feature_report=full_feature_report(plan),
                                    target_report=full_target_report(plan))
    assert result.issuance_eligible
    assert result.feature_exclusions == ()
    assert result.target_exclusions == ()
    assert len(result.valid_observed_target_hours) == 24
    assert len(result.potentially_scorable_target_hours) == 24
    assert result.potential_scoring_coverage == 1.0


@pytest.mark.parametrize("defect, reason", [
    ("null_hours", "null_measurement"),
    ("absent_hours", "missing_timestamp"),
    ("invalid_hours", "invalid_measurement_or_metadata"),
    ("duplicates", "duplicate_timestamp"),
])
def test_any_required_feature_problem_disables_whole_origin(defect, reason):
    plan = build_forecast_plan(utc(2024, 7, 15))
    affected = plan.required_features[0]
    times = [f.source_hour_utc for f in plan.required_features]
    feature_report = make_report(min(times), max(times), **{defect: (affected.source_hour_utc,)})
    result = assess_forecast_origin(plan, feature_report=feature_report,
                                    target_report=full_target_report(plan))
    assert not result.issuance_eligible
    assert any(issue.reason == reason and issue.requirement == affected
               for issue in result.feature_exclusions)
    assert len(result.valid_observed_target_hours) == 24
    assert result.potentially_scorable_target_hours == ()
    assert result.potential_scoring_coverage == 0


def test_feature_hours_absent_from_supplied_report_are_not_assumed_valid():
    plan = build_forecast_plan(utc(2024, 7, 15))
    report = make_report(plan.source_cutoff_utc, plan.source_cutoff_utc)
    result = assess_forecast_origin(plan, feature_report=report)
    assert not result.issuance_eligible
    assert any(item.reason == "not_validated" for item in result.feature_exclusions)
    assert result.potential_scoring_coverage is None


def test_target_null_does_not_disable_issuance_or_fabricate_score():
    plan = build_forecast_plan(utc(2024, 7, 15))
    null = plan.target_hours_utc[5]
    target_report = make_report(plan.target_hours_utc[0], plan.target_hours_utc[-1],
                                null_hours=(null,))
    result = assess_forecast_origin(plan, feature_report=full_feature_report(plan),
                                    target_report=target_report)
    assert result.issuance_eligible
    assert result.target_evidence_supplied
    assert len(result.potentially_scorable_target_hours) == 23
    assert result.potential_scoring_coverage == 23 / 24
    assert result.target_exclusions[0].reason == "null_measurement"
    assert null not in result.potentially_scorable_target_hours


def test_all_target_measurements_null_still_allows_issuance():
    plan = build_forecast_plan(utc(2025, 7, 15))
    target_report = make_report(plan.target_hours_utc[0], plan.target_hours_utc[-1],
                                null_hours=plan.target_hours_utc)
    result = assess_forecast_origin(plan, feature_report=full_feature_report(plan),
                                    target_report=target_report)
    assert result.issuance_eligible
    assert len(result.target_exclusions) == 24
    assert result.potentially_scorable_target_hours == ()
    assert result.potential_scoring_coverage == 0.0


def test_no_target_report_does_not_imply_missing_or_zero_targets():
    plan = build_forecast_plan(utc(2025, 7, 15))
    result = assess_forecast_origin(plan, feature_report=full_feature_report(plan))
    assert result.issuance_eligible
    assert not result.target_evidence_supplied
    assert result.target_exclusions == ()
    assert result.potential_scoring_coverage is None


def test_missing_invalid_duplicate_targets_are_not_scorable():
    plan = build_forecast_plan(utc(2025, 7, 15))
    t1, t2, t3 = plan.target_hours_utc[:3]
    report = make_report(plan.target_hours_utc[0], plan.target_hours_utc[-1],
                         absent_hours=(t1,), invalid_hours=(t2,), duplicates=(t3,))
    result = assess_forecast_origin(plan, feature_report=full_feature_report(plan),
                                    target_report=report)
    assert result.issuance_eligible
    assert len(result.potentially_scorable_target_hours) == 21
    assert {issue.reason for issue in result.target_exclusions} == {
        "missing_timestamp", "invalid_measurement_or_metadata", "duplicate_timestamp"
    }


def test_target_report_is_bounded_and_unverified_target_is_excluded():
    plan = build_forecast_plan(utc(2025, 7, 15))
    report = make_report(plan.target_hours_utc[0], plan.target_hours_utc[11])
    result = assess_forecast_origin(plan, feature_report=full_feature_report(plan),
                                    target_report=report)
    assert result.issuance_eligible
    assert len(result.valid_observed_target_hours) == 12
    assert len(result.target_exclusions) == 12
    assert all(ex.reason == "not_validated" for ex in result.target_exclusions)


def test_no_out_of_scope_forecast_issuance():
    plan = build_forecast_plan(utc(2026, 1, 1))
    result = assess_forecast_origin(plan, feature_report=full_feature_report(plan),
                                    target_report=full_target_report(plan))
    assert plan.partition is None
    assert not result.issuance_eligible
    assert result.feature_exclusions == ()
    assert len(result.valid_observed_target_hours) == 24
    assert result.potentially_scorable_target_hours == ()


def test_future_records_cannot_replace_a_missing_historical_lag():
    plan = build_forecast_plan(utc(2025, 7, 15))
    old = plan.required_features[0].source_hour_utc
    feature_report = make_report(min(f.source_hour_utc for f in plan.required_features),
                                 plan.target_hours_utc[-1], absent_hours=(old,))
    result = assess_forecast_origin(plan, feature_report=feature_report)
    assert not result.issuance_eligible
    assert any(ex.requirement.source_hour_utc == old and ex.reason == "missing_timestamp"
               for ex in result.feature_exclusions)
    assert all(f.source_hour_utc <= plan.source_cutoff_utc for f in plan.required_features)


def test_march_2024_anomaly_report_72_hours_with_22_nulls():
    start = utc(2024, 3, 9)
    end = utc(2024, 3, 11, 23)
    nulls = tuple(utc(2024, 3, 10, 7) + i * HOUR for i in range(22))
    report = make_report(start, end, null_hours=nulls)
    assert report.expected_hours == 72
    assert len(report.valid_hours) == 50
    assert len(report.null_hours) == 22
    assert report.null_intervals[0].start_utc == utc(2024, 3, 10, 7)
    assert report.null_intervals[0].end_utc == utc(2024, 3, 11, 4)
    assert report.null_intervals[0].hour_count == 22

    for origin, expected_null_targets, expected_unverified in (
        (utc(2024, 3, 10), 18, 0),
        (utc(2024, 3, 11), 4, 1),
    ):
        plan = build_forecast_plan(origin)
        result = assess_forecast_origin(plan, feature_report=full_feature_report(plan),
                                        target_report=report)
        assert result.issuance_eligible
        assert sum(issue.reason == "null_measurement" for issue in result.target_exclusions) == expected_null_targets
        assert sum(issue.reason == "not_validated" for issue in result.target_exclusions) == expected_unverified
        assert len(result.potentially_scorable_target_hours) == 24 - expected_null_targets - expected_unverified


def test_march_2024_null_gap_impacts_lag_features_without_imputation():
    nulls = tuple(utc(2024, 3, 10, 7) + i * HOUR for i in range(22))
    for origin, expected_missing in ((utc(2024, 3, 12), 18),
                                     (utc(2024, 3, 13), 4),
                                     (utc(2024, 3, 17), 18),
                                     (utc(2024, 3, 18), 4)):
        plan = build_forecast_plan(origin)
        required = [f.source_hour_utc for f in plan.required_features]
        report = make_report(min(required), max(required), null_hours=nulls)
        result = assess_forecast_origin(plan, feature_report=report)
        assert not result.issuance_eligible
        assert len(result.feature_exclusions) == expected_missing
        assert all(issue.reason == "null_measurement" for issue in result.feature_exclusions)


def test_validation_does_not_mutate_source_records():
    plan = build_forecast_plan(utc(2025, 7, 15))
    first = min(f.source_hour_utc for f in plan.required_features)
    original = [{"period_utc": first, "respondent": "PJM", "measurement_type": "D",
                 "units": "megawatthours", "demand_mwh": None}]
    pristine = [row.copy() for row in original]
    feature_report = validate_hourly_window(original, start_utc=first, end_utc=first)
    assess_forecast_origin(plan, feature_report=feature_report)
    assert original == pristine


@pytest.mark.parametrize("bad_plan, bad_feature, bad_target", [
    (None, None, None),
    ("bad", None, None),
])
def test_wrong_plan_type_rejected(bad_plan, bad_feature, bad_target):
    with pytest.raises(TypeError, match="plan"):
        assess_forecast_origin(bad_plan, feature_report=bad_feature, target_report=bad_target)


def test_wrong_report_type_rejected():
    plan = build_forecast_plan(utc(2024, 7, 15))
    with pytest.raises(TypeError, match="feature_report"):
        assess_forecast_origin(plan, feature_report=None)
    with pytest.raises(TypeError, match="target_report"):
        assess_forecast_origin(plan, feature_report=full_feature_report(plan), target_report="bad")


def test_tampered_plan_with_future_feature_rejected():
    plan = build_forecast_plan(utc(2025, 7, 15))
    required = plan.required_features[0]
    contaminated = replace(required, source_hour_utc=plan.origin_utc - HOUR)
    tampered = replace(plan, required_features=(contaminated,) + plan.required_features[1:])
    with pytest.raises(ValueError, match="canonical schedule"):
        assess_forecast_origin(tampered, feature_report=full_feature_report(plan))
