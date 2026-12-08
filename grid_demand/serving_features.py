"""Serving-only feature matrix; existing experiment modules remain unchanged."""
from dataclasses import dataclass
from datetime import datetime
from math import isfinite

from .forecast_contract import build_forecast_plan
from .forecasting_core import MODEL_VECTOR_COLUMNS, from_normalized_allowlist, model_vector
from .serving_contract import RequestError, parse_request

COLUMNS = (
    "lag_48_mwh", "lag_168_mwh", "horizon", "target_weekday_sin",
    "target_weekday_cos", "target_month_sin", "target_month_cos",
)


@dataclass(frozen=True)
class ServingFeatures:
    origin_utc: datetime
    source_cutoff_utc: datetime
    targets: tuple[datetime, ...]
    matrix: tuple[tuple[float, ...], ...]


def prepare_features(raw: object) -> ServingFeatures:
    request = parse_request(raw)
    try:
        plan = build_forecast_plan(request.origin_utc, lag_hours=(48, 168))
    except (ValueError, OverflowError):
        raise RequestError("INVALID_ORIGIN", "Forecast origin is outside supported timestamp arithmetic.") from None
    if MODEL_VECTOR_COLUMNS != COLUMNS:
        raise RuntimeError("Unexpected model vector contract")
    required = {(x.horizon, x.lag_hours): x.source_hour_utc for x in plan.required_features}
    if len(required) != 48 or len(set(required.values())) != 48 or len(plan.target_hours_utc) != 24:
        raise RuntimeError("Unexpected forecast plan dimensions")
    supplied = {x.period_utc: x.demand_mwh for x in request.observations}
    if any(t > plan.source_cutoff_utc for t in supplied):
        raise RequestError("OBSERVATION_AFTER_CUTOFF", "Observation is later than the source cutoff.")
    if supplied.keys() != set(required.values()):
        raise RequestError("UNEXPECTED_OBSERVATION", "Observation timestamps must match the exact required lag schedule.")
    vectors = []
    for h, target in enumerate(plan.target_hours_utc, start=1):
        row = from_normalized_allowlist({
            "lag_48_mwh": supplied[required[h, 48]],
            "lag_168_mwh": supplied[required[h, 168]],
            "horizon": h,
            "target_hour_utc": target.hour,
            "target_weekday_utc": target.weekday(),
            "target_month_utc": target.month,
        })
        vector = model_vector(row)
        if len(vector) != 7 or not all(isfinite(x) for x in vector):
            raise RuntimeError("Invalid feature vector")
        vectors.append(vector)
    return ServingFeatures(plan.origin_utc, plan.source_cutoff_utc, plan.target_hours_utc, tuple(vectors))
