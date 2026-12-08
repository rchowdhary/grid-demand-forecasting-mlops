"""WP-03.2B.2B REVIEW DRAFT: strict, read-free development feature adapter.

This module never opens a path or accesses any data source. Callers supply
canonical JSONL lines or already-decoded synthetic feature dictionaries.
Only train and validation feature records are accepted. Predictions receive
only NormalizedForecastFeatures, not transport identity or scoring evidence.

Not an authorization to fit models, access genuine observations, or modify a
repository. Requires the separately approved WP-03.2B.1 forecasting_core.py
and the accepted grid_demand.forecast_contract.build_forecast_plan().
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from math import isfinite
from typing import Any

from .forecast_contract import build_forecast_plan
from .forecasting_core import (
    SOURCE_MODEL_INPUT_ALLOWLIST,
    NormalizedForecastFeatures,
    OriginFeatureBatch,
    from_normalized_allowlist,
)


DEVELOPMENT_STAGES = frozenset({"train", "validation"})
ROUTING_FIELDS = frozenset({"forecast_partition", "origin_utc", "target_period_utc"})
FEATURE_RECORD_FIELDS = frozenset(SOURCE_MODEL_INPUT_ALLOWLIST) | ROUTING_FIELDS
MAX_LINE_BYTES = 65536


class FeatureAdapterError(ValueError):
    """Fail-closed contract, serialization, or chronology violation."""


def _require_stage(stage: object) -> str:
    if type(stage) is not str or stage not in DEVELOPMENT_STAGES:
        raise FeatureAdapterError("only train and validation feature stages are authorized")
    return stage


def _timestamp(value: object, *, field: str) -> datetime:
    """Require exact YYYY-MM-DDTHH:MM:SSZ, canonical UTC and whole-hour."""
    if type(value) is not str or len(value) != 20:
        raise FeatureAdapterError(f"{field}: canonical UTC timestamp string required")
    try:
        instant = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
    except ValueError as exc:
        raise FeatureAdapterError(f"{field}: invalid UTC timestamp") from exc
    if (
        instant.strftime("%Y-%m-%dT%H:%M:%SZ") != value
        or instant.minute != 0
        or instant.second != 0
        or instant.microsecond != 0
    ):
        raise FeatureAdapterError(f"{field}: noncanonical hourly timestamp")
    return instant


def _positive_number(value: object, *, field: str) -> float:
    if type(value) not in (int, float):
        raise FeatureAdapterError(f"{field}: positive JSON number required")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise FeatureAdapterError(f"{field}: cannot convert to finite float") from exc
    if not isfinite(result) or result <= 0:
        raise FeatureAdapterError(f"{field}: finite positive demand required")
    return result


def _exact_integer(value: object, *, field: str, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise FeatureAdapterError(f"{field}: integer in [{low}, {high}] required")
    return value


@dataclass(frozen=True)
class FeatureIdentity:
    """Routing/consistency metadata: never enter a fitted predictor matrix."""

    forecast_partition: str
    origin_utc: datetime
    horizon: int
    target_period_utc: datetime


@dataclass(frozen=True)
class AdaptedFeatureRecord:
    """Transport identity is separated from the exact six model inputs."""

    identity: FeatureIdentity
    features: NormalizedForecastFeatures


@dataclass(frozen=True)
class RoutedOriginBatch:
    """Development-stage identity is retained outside the predictive batch."""

    forecast_partition: str
    batch: OriginFeatureBatch

    def __post_init__(self) -> None:
        _require_stage(self.forecast_partition)
        if not isinstance(self.batch, OriginFeatureBatch):
            raise TypeError("batch must be OriginFeatureBatch")
        plan = build_forecast_plan(self.batch.origin_utc)
        if plan.partition is None or plan.partition.value != self.forecast_partition:
            raise FeatureAdapterError("batch origin partition mismatch")


def adapt_feature_record(raw: object, *, stage: str) -> AdaptedFeatureRecord:
    """Validate an exact raw feature record; strip all transport metadata.

    The accepted writer emits 9 fields: 6 model fields, plus partition,
    origin and target-period routing metadata. It emits no target values,
    quality masks, exclusion reasons or lineage in features.jsonl.
    """
    stage = _require_stage(stage)
    if type(raw) is not dict:
        raise FeatureAdapterError("feature record must be a JSON object")
    if any(type(key) is not str for key in raw):
        raise FeatureAdapterError("feature-record keys must be strings")
    if set(raw) != FEATURE_RECORD_FIELDS:
        missing = sorted(FEATURE_RECORD_FIELDS - set(raw))
        extra = sorted(set(raw) - FEATURE_RECORD_FIELDS)
        raise FeatureAdapterError(f"feature-record fields mismatch: missing={missing}, extra={extra}")
    if type(raw["forecast_partition"]) is not str or raw["forecast_partition"] != stage:
        raise FeatureAdapterError("forecast_partition does not match authorized stage")

    origin = _timestamp(raw["origin_utc"], field="origin_utc")
    target = _timestamp(raw["target_period_utc"], field="target_period_utc")
    horizon = _exact_integer(raw["horizon"], field="horizon", low=1, high=24)
    if origin.hour != 0:
        raise FeatureAdapterError("origin_utc must be UTC midnight")

    # Reuse the accepted authoritative plan; do not create another scheduler.
    plan = build_forecast_plan(origin)
    if plan.partition is None or plan.partition.value != stage:
        raise FeatureAdapterError("origin is not in the authorized development stage")
    if target != plan.target_hours_utc[horizon - 1]:
        raise FeatureAdapterError("target_period_utc violates the accepted horizon schedule")
    if (
        _exact_integer(raw["target_hour_utc"], field="target_hour_utc", low=0, high=23),
        _exact_integer(raw["target_weekday_utc"], field="target_weekday_utc", low=0, high=6),
        _exact_integer(raw["target_month_utc"], field="target_month_utc", low=1, high=12),
    ) != (target.hour, target.weekday(), target.month):
        raise FeatureAdapterError("serialized calendar fields do not match target timestamp")

    lag_48 = _positive_number(raw["lag_48_mwh"], field="lag_48_mwh")
    lag_168 = _positive_number(raw["lag_168_mwh"], field="lag_168_mwh")
    approved = {
        "lag_48_mwh": lag_48,
        "lag_168_mwh": lag_168,
        "horizon": horizon,
        "target_hour_utc": raw["target_hour_utc"],
        "target_weekday_utc": raw["target_weekday_utc"],
        "target_month_utc": raw["target_month_utc"],
    }
    features = from_normalized_allowlist(approved)
    return AdaptedFeatureRecord(
        identity=FeatureIdentity(stage, origin, horizon, target),
        features=features,
    )


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, value in pairs:
        if name in result:
            raise FeatureAdapterError("duplicate JSON object key")
        result[name] = value
    return result


def _reject_constant(value: str) -> None:
    raise FeatureAdapterError(f"nonstandard JSON numeric constant: {value}")


def decode_canonical_feature_line(raw_line: object) -> dict[str, Any]:
    """Decode one original-writer canonical JSONL line, including terminal LF.

    Equivalent encoding to accepted canon(): sort_keys=True, compact
    separators, ensure_ascii=True, allow_nan=False. This function performs
    no file or network I/O; the caller supplies bytes in memory.
    """
    if type(raw_line) is not bytes:
        raise FeatureAdapterError("JSONL record must be supplied as bytes")
    if not (1 < len(raw_line) <= MAX_LINE_BYTES):
        raise FeatureAdapterError("JSONL record exceeds bounds or is empty")
    if not raw_line.endswith(b"\n"):
        raise FeatureAdapterError("canonical JSONL record requires terminal LF")
    payload = raw_line[:-1]
    if b"\n" in payload or b"\r" in payload:
        raise FeatureAdapterError("embedded line ending or CRLF is prohibited")
    try:
        record = json.loads(
            payload,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
        canonical = json.dumps(
            record, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
            allow_nan=False,
        ).encode("ascii")
    except (ValueError, UnicodeError, TypeError, OverflowError, RecursionError) as exc:
        raise FeatureAdapterError("invalid canonical JSONL feature record") from exc
    if canonical != payload:
        raise FeatureAdapterError("noncanonical JSONL byte representation")
    if type(record) is not dict:
        raise FeatureAdapterError("JSONL feature record must be a JSON object")
    return record


def adapt_feature_partition(
    records: Iterable[dict[str, object]], *, stage: str
) -> tuple[RoutedOriginBatch, ...]:
    """Fail closed for incomplete or out-of-order 24-horizon origin groups.

    Gaps in origin dates are permitted because some scheduled origins are
    issuance-ineligible; out-of-order, duplicate, or partial groups are not.
    This does not inspect any other file or infer issuance for omitted origins.
    """
    stage = _require_stage(stage)
    result: list[RoutedOriginBatch] = []
    current_origin: datetime | None = None
    current_rows: list[NormalizedForecastFeatures] = []
    seen_any = False

    def finish() -> None:
        if current_origin is None:
            return
        if len(current_rows) != 24:
            raise FeatureAdapterError("incomplete 24-horizon origin group")
        result.append(RoutedOriginBatch(
            stage, OriginFeatureBatch(current_origin, tuple(current_rows))
        ))

    for raw in records:
        seen_any = True
        adapted = adapt_feature_record(raw, stage=stage)
        identity = adapted.identity
        if current_origin is None:
            current_origin = identity.origin_utc
        elif identity.origin_utc != current_origin:
            finish()
            if identity.origin_utc <= current_origin:
                raise FeatureAdapterError("origin groups must be strictly chronological")
            current_origin = identity.origin_utc
            current_rows = []
        if identity.horizon != len(current_rows) + 1:
            raise FeatureAdapterError("horizons must appear exactly once in order 1..24")
        current_rows.append(adapted.features)

    if not seen_any:
        raise FeatureAdapterError("empty feature partition is not authorized")
    finish()
    return tuple(result)


def adapt_canonical_feature_lines(
    lines: Iterable[bytes], *, stage: str
) -> tuple[RoutedOriginBatch, ...]:
    """Pure in-memory wrapper; caller controls the eventual I/O boundary."""
    return adapt_feature_partition(
        (decode_canonical_feature_line(line) for line in lines), stage=stage
    )
