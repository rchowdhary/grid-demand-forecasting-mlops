"""Forecast issuance and potential scoring eligibility from validated hours.

This module NEVER predicts, fills NULL data, or reads an EIA endpoint. It
operates on QualityReport results supplied by the bounded hourly validator.
"""

from dataclasses import dataclass
from datetime import datetime

from .contracts import QualityReport
from .forecast_contract import ForecastPlan, RequiredFeature, build_forecast_plan


@dataclass(frozen=True)
class FeatureExclusion:
    requirement: RequiredFeature
    reason: str


@dataclass(frozen=True)
class TargetExclusion:
    target_hour_utc: datetime
    reason: str


@dataclass(frozen=True)
class OriginEligibility:
    origin_utc: datetime
    issuance_eligible: bool
    feature_exclusions: tuple[FeatureExclusion, ...]
    target_evidence_supplied: bool
    valid_observed_target_hours: tuple[datetime, ...]
    target_exclusions: tuple[TargetExclusion, ...]
    potentially_scorable_target_hours: tuple[datetime, ...]

    @property
    def potential_scoring_coverage(self) -> float | None:
        """Fraction of 24 target hours; None if targets weren't evaluated.

        Zero means no scorable pairs are available, not that actual predictions
        were issued or that the missing target values were equal to zero.
        """
        if not self.target_evidence_supplied:
            return None
        return len(self.potentially_scorable_target_hours) / 24


def _reason(report: QualityReport, hour: datetime) -> str:
    if hour in report.null_hours:
        return "null_measurement"
    if hour in report.missing_hours:
        return "missing_timestamp"
    if hour in report.duplicate_hours:
        return "duplicate_timestamp"
    if hour in report.invalid_hours:
        return "invalid_measurement_or_metadata"
    return "not_validated"


def assess_forecast_origin(
    plan: ForecastPlan,
    *,
    feature_report: QualityReport,
    target_report: QualityReport | None = None,
) -> OriginEligibility:
    """Reject incomplete source lags; report target validity independently.

    Only the plan's allowed, fixed source timestamps are examined. Other
    hours (including future timestamps) in feature_report cannot be features.
    The caller must use a report created from the appropriate trusted snapshot.
    """
    if not isinstance(plan, ForecastPlan):
        raise TypeError("plan must be a ForecastPlan")
    if plan != build_forecast_plan(plan.origin_utc, lag_hours=plan.lag_hours):
        raise ValueError("forecast plan fails canonical schedule or leakage checks")
    if not isinstance(feature_report, QualityReport):
        raise TypeError("feature_report must be a QualityReport")
    if target_report is not None and not isinstance(target_report, QualityReport):
        raise TypeError("target_report must be a QualityReport or None")

    exclusions = tuple(
        FeatureExclusion(required, _reason(feature_report, required.source_hour_utc))
        for required in plan.required_features
        if required.source_hour_utc not in feature_report.valid_hours
    )
    issuance_eligible = plan.partition is not None and not exclusions

    if target_report is None:
        valid_targets: tuple[datetime, ...] = ()
        target_exclusions: tuple[TargetExclusion, ...] = ()
        potential: tuple[datetime, ...] = ()
    else:
        valid_targets = tuple(
            hour for hour in plan.target_hours_utc if hour in target_report.valid_hours
        )
        target_exclusions = tuple(
            TargetExclusion(hour, _reason(target_report, hour))
            for hour in plan.target_hours_utc
            if hour not in target_report.valid_hours
        )
        potential = valid_targets if issuance_eligible else ()

    return OriginEligibility(
        origin_utc=plan.origin_utc,
        issuance_eligible=issuance_eligible,
        feature_exclusions=exclusions,
        target_evidence_supplied=target_report is not None,
        valid_observed_target_hours=valid_targets,
        target_exclusions=target_exclusions,
        potentially_scorable_target_hours=potential,
    )
