"""Synthetic-only predictor boundary. No model loading, training or evaluation."""
from collections.abc import Sequence
from math import isfinite
from numbers import Real
from typing import Protocol

from .serving_contract import stamp
from .serving_features import prepare_features

MODEL_ID = "synthetic_weekly_naive_v1"
EXECUTION_MODE = "synthetic"


class ForecastPredictor(Protocol):
    def predict(self, matrix: tuple[tuple[float, ...], ...]) -> Sequence[float]: ...


class PredictionError(RuntimeError):
    pass


class SyntheticWeeklyNaive:
    def predict(self, matrix: tuple[tuple[float, ...], ...]) -> tuple[float, ...]:
        return tuple(row[1] for row in matrix)


def validate_predictions(values: object) -> tuple[float, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)) or len(values) != 24:
        raise PredictionError("Expected 24 scalar predictions")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise PredictionError("Prediction is not a real number")
        try:
            number = float(value)
        except (ValueError, OverflowError):
            raise PredictionError("Invalid numeric prediction") from None
        if not isfinite(number):
            raise PredictionError("Prediction is not finite")
        result.append(number)
    return tuple(result)


def forecast(raw: object, predictor: ForecastPredictor) -> dict:
    features = prepare_features(raw)
    predictions = validate_predictions(predictor.predict(features.matrix))
    return {
        "schema_version": "v1",
        "region": "PJM",
        "measurement_type": "D",
        "unit": "MWh",
        "origin_utc": stamp(features.origin_utc),
        "source_cutoff_utc": stamp(features.source_cutoff_utc),
        "model_id": MODEL_ID,
        "execution_mode": EXECUTION_MODE,
        "forecasts": [
            {"horizon": h, "target_period_utc": stamp(target), "predicted_mwh": value}
            for h, (target, value) in enumerate(zip(features.targets, predictions, strict=True), 1)
        ],
    }
