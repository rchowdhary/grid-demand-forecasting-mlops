"""WP-03.2B.3A REVIEW DRAFT: complete-issuance validation diagnostics.

Read-free, immutable, deterministic scoring. Scoring evidence is joined only
*after* predictions exist; non-scorable targets remain in forecast coverage.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
from math import isfinite, sqrt

from .forecasting_adapter import RoutedOriginBatch
from .forecasting_core import ForecastPrediction
from .forecasting_targets import TargetEvidence, _feature_keys


class EvaluationError(ValueError):
    """Unpaired, missing, invalid, or biased candidate scoring evidence."""


@dataclass(frozen=True)
class ErrorMetrics:
    count: int
    mae: float | None
    rmse: float | None
    mean_error: float | None


@dataclass(frozen=True)
class ValidationReport:
    forecast_origins: int
    prediction_rows: int
    scorable_rows: int
    nonscorable_rows: int
    scoring_coverage: float
    overall: ErrorMetrics
    by_horizon: tuple[tuple[int, ErrorMetrics], ...]
    by_target_month: tuple[tuple[int, ErrorMetrics], ...]
    scheduled_origins: int | None
    issuance_coverage: float | None
    scoring_key_sha256: str
    scoring_evidence_sha256: str


def _metrics(errors: Sequence[float]) -> ErrorMetrics:
    n = len(errors)
    if n == 0:
        return ErrorMetrics(0, None, None, None)
    mae = sum(abs(err) for err in errors) / n
    rmse = sqrt(sum(err * err for err in errors) / n)
    bias = sum(errors) / n
    if not all(isfinite(value) for value in (mae, rmse, bias)):
        raise EvaluationError("nonfinite aggregate evaluation metric")
    return ErrorMetrics(n, mae, rmse, bias)


def score_validation_forecasts(
    validation_batches: Sequence[RoutedOriginBatch],
    predictions: Sequence[ForecastPrediction],
    validation_evidence: Sequence[TargetEvidence],
    *,
    scheduled_origins: int | None = None,
) -> ValidationReport:
    """Require every issued forecast; score the entire *common* target mask.

    This function is called independently per candidate, always with the same
    independently aligned validation evidence. No candidate-specific dropping.
    """
    expected = _feature_keys(validation_batches, "validation")
    if len(predictions) != len(expected) or len(validation_evidence) != len(expected):
        raise EvaluationError("predictions and target evidence must cover every feature key")
    horizon_errors: dict[int, list[float]] = {h: [] for h in range(1, 25)}
    month_errors: dict[int, list[float]] = {m: [] for m in range(1, 13)}
    overall_errors: list[float] = []
    mask_hash = hashlib.sha256()
    evidence_hash = hashlib.sha256()
    for key, prediction, target in zip(expected, predictions, validation_evidence, strict=True):
        if not isinstance(prediction, ForecastPrediction):
            raise EvaluationError("prediction must be ForecastPrediction")
        if prediction.origin_utc != key.origin_utc or prediction.horizon != key.horizon:
            raise EvaluationError("forecast keys do not match expected schedule")
        if not isfinite(prediction.predicted_mwh) or prediction.predicted_mwh <= 0:
            raise EvaluationError("invalid or nonphysical forecast; no selective filtering")
        if not isinstance(target, TargetEvidence) or target.identity != key:
            raise EvaluationError("target evidence not independently aligned by exact key")
        key_line = (
            f"{key.forecast_partition}|{key.origin_utc.isoformat()}|{key.horizon}|"
            f"{key.target_period_utc.isoformat()}|{int(target.potentially_scorable)}"
        )
        mask_hash.update((key_line + "\n").encode("ascii"))
        numeric_label = (format(target.target_mwh, ".17g")
                         if target.target_mwh is not None else "NULL")
        evidence_hash.update((key_line + "|" + numeric_label + "\n").encode("ascii"))
        if target.potentially_scorable:
            assert target.target_mwh is not None
            err = prediction.predicted_mwh - target.target_mwh
            if not isfinite(err):
                raise EvaluationError("invalid error magnitude")
            overall_errors.append(err)
            horizon_errors[key.horizon].append(err)
            month_errors[key.target_period_utc.month].append(err)
    issuance_count = len(validation_batches)
    if scheduled_origins is not None:
        if type(scheduled_origins) is not int or scheduled_origins < issuance_count:
            raise EvaluationError("scheduled origin count must include all issued origins")
    return ValidationReport(
        forecast_origins=issuance_count,
        prediction_rows=len(expected),
        scorable_rows=len(overall_errors),
        nonscorable_rows=len(expected) - len(overall_errors),
        scoring_coverage=len(overall_errors) / len(expected),
        overall=_metrics(overall_errors),
        by_horizon=tuple((h, _metrics(horizon_errors[h])) for h in range(1, 25)),
        by_target_month=tuple((m, _metrics(month_errors[m])) for m in range(1, 13)),
        scheduled_origins=scheduled_origins,
        issuance_coverage=None if scheduled_origins is None else issuance_count / scheduled_origins,
        scoring_key_sha256=mask_hash.hexdigest(),
        scoring_evidence_sha256=evidence_hash.hexdigest(),
    )


def compare_candidate_reports(
    reports: Mapping[str, ValidationReport],
) -> tuple[tuple[str, float, float], ...]:
    """Return MAE-ranked results only, NOT a final model-selection decision.

    Requires identical scoring identity and mask across all candidates. The
    complexity tolerance and winner selection still require explicit freeze.
    """
    if not reports:
        raise EvaluationError("at least one candidate report is required")
    baseline: ValidationReport | None = None
    results: list[tuple[str, float, float]] = []
    for name, report in reports.items():
        if type(name) is not str or not name or not isinstance(report, ValidationReport):
            raise EvaluationError("invalid candidate/report entry")
        if report.overall.mae is None or report.overall.rmse is None:
            raise EvaluationError("candidate has no scorable validation rows")
        if baseline is None:
            baseline = report
        elif (
            report.scoring_key_sha256 != baseline.scoring_key_sha256
            or report.scoring_evidence_sha256 != baseline.scoring_evidence_sha256
            or report.prediction_rows != baseline.prediction_rows
            or report.scorable_rows != baseline.scorable_rows
            or report.forecast_origins != baseline.forecast_origins
        ):
            raise EvaluationError("candidate scoring sets differ")
        results.append((name, report.overall.mae, report.overall.rmse))
    return tuple(sorted(results, key=lambda row: (row[1], row[2], row[0])))
