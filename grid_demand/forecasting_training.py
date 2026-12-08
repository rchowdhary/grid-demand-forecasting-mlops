"""WP-03.2B.3A REVIEW DRAFT: fixed-fit development-only forecasting.

No I/O, implicit fitting, global state, MLflow, random splitting, or held-out
support. These functions would fit only if explicitly called in a future,
separately authorized runtime checkpoint. No fitting occurs by importing here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite

import numpy as np

from .forecasting_adapter import RoutedOriginBatch
from .forecasting_core import ForecastPrediction, model_matrix, model_vector
from .forecasting_models import (
    make_hist_gradient_boosting_candidate,
    make_ridge_candidate,
)
from .forecasting_targets import TargetEvidence, _feature_keys


FIRST_SCHEDULED_VALIDATION_ORIGIN = datetime(2024, 1, 1, tzinfo=timezone.utc)


class TrainingContractError(ValueError):
    """Fit-time information boundary or approved-configuration violation."""


@dataclass(frozen=True)
class TrainingSelection:
    """Only authorized scorable training labels before simulated fit cutoff."""

    fit_cutoff_utc: datetime
    X: tuple[tuple[float, ...], ...]
    y: tuple[float, ...]
    total_training_rows: int
    excluded_nonscorable: int
    excluded_late_labels: int

    def __post_init__(self) -> None:
        if self.fit_cutoff_utc.tzinfo != timezone.utc:
            raise TrainingContractError("fit cutoff must be UTC")
        if not self.X or len(self.X) != len(self.y):
            raise TrainingContractError("empty or misaligned training selection")
        if len(self.X) + self.excluded_nonscorable + self.excluded_late_labels != self.total_training_rows:
            raise TrainingContractError("training selection accounting mismatch")
        if any(len(row) != 7 or not all(isfinite(v) for v in row) for row in self.X):
            raise TrainingContractError("invalid seven-dimensional feature vector")
        if any(not isfinite(v) or v <= 0 for v in self.y):
            raise TrainingContractError("invalid training targets")


def select_initial_training_labels(
    training_batches: Sequence[RoutedOriginBatch],
    training_evidence: Sequence[TargetEvidence],
    validation_batches: Sequence[RoutedOriginBatch],
) -> TrainingSelection:
    """Fixed-fit replay: fitted label <= first SCHEDULED val origin - 24h.

    Conservatively uses the accepted partition boundary, not the first
    issuance-eligible validation origin (which could be later). This is NOT
    proof of historical publication availability. Training evidence must be
    keyed/aligned independently. Validation targets are never passed in.
    """
    train_keys = _feature_keys(training_batches, "train")
    validation_keys = _feature_keys(validation_batches, "validation")
    if len(train_keys) != len(training_evidence):
        raise TrainingContractError("training evidence length mismatch")
    if validation_keys[0].origin_utc < FIRST_SCHEDULED_VALIDATION_ORIGIN:
        raise TrainingContractError("validation starts before accepted scheduled boundary")
    if train_keys[-1].origin_utc >= FIRST_SCHEDULED_VALIDATION_ORIGIN:
        raise TrainingContractError("training origin must precede scheduled validation")
    cutoff = FIRST_SCHEDULED_VALIDATION_ORIGIN - timedelta(hours=24)
    vectors: list[tuple[float, ...]] = []
    targets: list[float] = []
    excluded_nonscorable = 0
    excluded_late = 0
    index = 0
    for routed in training_batches:
        for row in routed.batch.rows:
            key = train_keys[index]
            evidence = training_evidence[index]
            index += 1
            if not isinstance(evidence, TargetEvidence) or evidence.identity != key:
                raise TrainingContractError("training target and feature identity mismatch")
            if not evidence.potentially_scorable:
                excluded_nonscorable += 1
                continue
            if key.target_period_utc > cutoff:
                excluded_late += 1
                continue
            vectors.append(model_vector(row))
            assert evidence.target_mwh is not None
            targets.append(evidence.target_mwh)
    return TrainingSelection(
        cutoff, tuple(vectors), tuple(targets), len(train_keys),
        excluded_nonscorable, excluded_late,
    )


@dataclass(frozen=True)
class MLCandidateSpec:
    """Explicit, bounded candidate parameters; no implicit hyperparameter tuning."""

    identifier: str
    family: str
    alpha: float | None = None
    max_iter: int | None = None
    learning_rate: float | None = None
    max_leaf_nodes: int | None = None
    random_state: int = 0

    def __post_init__(self) -> None:
        if type(self.identifier) is not str or not self.identifier or not self.identifier.isascii():
            raise TrainingContractError("candidate identifier must be nonempty ASCII")
        if self.family == "ridge":
            if self.alpha is None or any(
                value is not None for value in (self.max_iter, self.learning_rate, self.max_leaf_nodes)
            ) or self.random_state != 0:
                raise TrainingContractError("invalid Ridge configuration")
            make_ridge_candidate(alpha=self.alpha)
        elif self.family == "hgb":
            if self.alpha is not None or any(
                value is None for value in (self.max_iter, self.learning_rate, self.max_leaf_nodes)
            ):
                raise TrainingContractError("invalid histogram boosting configuration")
            make_hist_gradient_boosting_candidate(
                max_iter=self.max_iter, learning_rate=self.learning_rate,
                max_leaf_nodes=self.max_leaf_nodes, random_state=self.random_state,
            )
        else:
            raise TrainingContractError("candidate must be ridge or hgb")


def proposed_bounded_specs() -> tuple[MLCandidateSpec, ...]:
    """PROPOSAL ONLY: values need explicit pre-genuine-fit freezing."""
    return (
        MLCandidateSpec("ridge_a0_1", "ridge", alpha=0.1),
        MLCandidateSpec("ridge_a1", "ridge", alpha=1.0),
        MLCandidateSpec("ridge_a10", "ridge", alpha=10.0),
        MLCandidateSpec("hgb_100_005_15", "hgb", max_iter=100, learning_rate=0.05, max_leaf_nodes=15),
        MLCandidateSpec("hgb_150_005_31", "hgb", max_iter=150, learning_rate=0.05, max_leaf_nodes=31),
        MLCandidateSpec("hgb_100_010_15", "hgb", max_iter=100, learning_rate=0.10, max_leaf_nodes=15),
        MLCandidateSpec("hgb_150_010_31", "hgb", max_iter=150, learning_rate=0.10, max_leaf_nodes=31),
    )


@dataclass(frozen=True)
class FittedMLCandidate:
    identifier: str
    family: str
    estimator: object
    fit_rows: int
    fit_cutoff_utc: datetime


def fit_ml_candidate(selection: TrainingSelection, spec: MLCandidateSpec) -> FittedMLCandidate:
    """Explicit future call ONLY. No train/validation split or early-stopping split."""
    if not isinstance(selection, TrainingSelection) or not isinstance(spec, MLCandidateSpec):
        raise TypeError("selection and candidate spec required")
    if spec.family == "ridge":
        estimator = make_ridge_candidate(alpha=spec.alpha)
    else:
        estimator = make_hist_gradient_boosting_candidate(
            max_iter=spec.max_iter, learning_rate=spec.learning_rate,
            max_leaf_nodes=spec.max_leaf_nodes, random_state=spec.random_state,
        )
    estimator.fit(np.asarray(selection.X, dtype=np.float64), np.asarray(selection.y, dtype=np.float64))
    return FittedMLCandidate(
        spec.identifier, spec.family, estimator, len(selection.y), selection.fit_cutoff_utc
    )


def predict_ml_candidate(
    fitted: FittedMLCandidate,
    validation_batches: Sequence[RoutedOriginBatch],
) -> tuple[ForecastPrediction, ...]:
    """Prediction-only: no access to targets, masks, quality reasons, or lineage."""
    if not isinstance(fitted, FittedMLCandidate):
        raise TypeError("fitted candidate required")
    _feature_keys(validation_batches, "validation")
    matrix = tuple(vector for routed in validation_batches for vector in model_matrix(routed.batch))
    results = fitted.estimator.predict(np.asarray(matrix, dtype=np.float64))
    if len(results) != len(matrix):
        raise TrainingContractError("model returned incorrect number of forecasts")
    predictions: list[ForecastPrediction] = []
    index = 0
    for routed in validation_batches:
        for horizon in range(1, 25):
            value = results[index]
            index += 1
            if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
                raise TrainingContractError("model predicted non-scalar or boolean")
            try:
                numeric = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise TrainingContractError("model prediction is not numeric") from exc
            if not isfinite(numeric) or numeric <= 0:
                raise TrainingContractError("model produced nonfinite or nonpositive demand; no clipping")
            predictions.append(ForecastPrediction(routed.batch.origin_utc, horizon, numeric))
    return tuple(predictions)
