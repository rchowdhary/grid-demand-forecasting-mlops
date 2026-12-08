"""WP-03.2B.3A REVIEW DRAFT: target/scoring evidence adapter.

Pure in-memory functions. No dataset/file/network I/O, fitted estimators, or MLflow.
Target evidence is kept separate from model-input features. Development stages
only; held-out numerical access is not supported or authorized.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from math import isfinite
from typing import Any

from .forecast_contract import build_forecast_plan
from .forecasting_adapter import FeatureIdentity, RoutedOriginBatch


TARGET_FIELDS = frozenset({
    "forecast_partition", "origin_utc", "horizon", "target_period_utc",
    "potentially_scorable", "target_mwh", "exclusion_reason",
})
DEVELOPMENT_STAGES = frozenset({"train", "validation"})
EXCLUSION_REASONS = frozenset({
    "null_measurement", "missing_timestamp", "quarantined_source_window",
    "cross_partition_target_not_authorized", "target_outside_acquisition_scope",
})
MAX_TARGET_LINE_BYTES = 65536  # proposed defensive bound, not a WP-02 contract value


class TargetEvidenceError(ValueError):
    """Target-evidence shape, authorization, identity, or alignment violation."""


def _stage(value: object) -> str:
    if type(value) is not str or value not in DEVELOPMENT_STAGES:
        raise TargetEvidenceError("target evidence restricted to train/validation")
    return value


def _utc_hour(value: object, name: str) -> datetime:
    if type(value) is not str or len(value) != 20:
        raise TargetEvidenceError(f"{name}: canonical UTC hour required")
    try:
        result = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
    except ValueError as exc:
        raise TargetEvidenceError(f"{name}: invalid UTC hour") from exc
    if result.strftime("%Y-%m-%dT%H:%M:%SZ") != value or result.minute != 0:
        raise TargetEvidenceError(f"{name}: noncanonical UTC hour")
    return result


def _positive_number(value: object) -> float:
    if type(value) not in (int, float):
        raise TargetEvidenceError("scorable target requires positive JSON number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise TargetEvidenceError("scorable target cannot convert to float") from exc
    if not isfinite(result) or result <= 0:
        raise TargetEvidenceError("scorable target must be positive and finite")
    return result


@dataclass(frozen=True)
class TargetEvidence:
    """Scoring-only evidence; do not pass into model_vector or estimator.predict."""

    identity: FeatureIdentity
    potentially_scorable: bool
    target_mwh: float | None
    exclusion_reason: str | None

    def __post_init__(self) -> None:
        if not isinstance(self.identity, FeatureIdentity):
            raise TypeError("target identity must be FeatureIdentity")
        _stage(self.identity.forecast_partition)
        if type(self.potentially_scorable) is not bool:
            raise TargetEvidenceError("potentially_scorable must be boolean")
        if self.potentially_scorable:
            object.__setattr__(self, "target_mwh", _positive_number(self.target_mwh))
            if self.exclusion_reason is not None:
                raise TargetEvidenceError("scorable target cannot have exclusion")
        elif self.target_mwh is not None or self.exclusion_reason not in EXCLUSION_REASONS:
            raise TargetEvidenceError("unscorable target must be null with approved reason")


def adapt_target_record(raw: object, *, stage: str) -> TargetEvidence:
    """Strictly validate accepted writer's seven-field target JSON object."""
    stage = _stage(stage)
    if type(raw) is not dict or any(type(key) is not str for key in raw):
        raise TargetEvidenceError("target record must have string-keyed JSON object")
    if set(raw) != TARGET_FIELDS:
        raise TargetEvidenceError("target record has missing or unexpected fields")
    if raw["forecast_partition"] != stage or type(raw["forecast_partition"]) is not str:
        raise TargetEvidenceError("target partition mismatch")
    origin = _utc_hour(raw["origin_utc"], "origin_utc")
    target = _utc_hour(raw["target_period_utc"], "target_period_utc")
    horizon = raw["horizon"]
    if type(horizon) is not int or not 1 <= horizon <= 24:
        raise TargetEvidenceError("invalid target horizon")
    if origin.hour != 0:
        raise TargetEvidenceError("target origin must be UTC midnight")
    plan = build_forecast_plan(origin)
    if plan.partition is None or plan.partition.value != stage:
        raise TargetEvidenceError("target outside development partition")
    if target != plan.target_hours_utc[horizon - 1]:
        raise TargetEvidenceError("target hour violates canonical schedule")
    return TargetEvidence(
        FeatureIdentity(stage, origin, horizon, target),
        raw["potentially_scorable"],
        raw["target_mwh"],
        raw["exclusion_reason"],
    )


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise TargetEvidenceError("duplicate JSON key")
        result[key] = value
    return result


def _forbidden_constant(value: str) -> None:
    raise TargetEvidenceError(f"nonstandard JSON numeric constant: {value}")


def decode_canonical_target_line(line: object) -> dict[str, Any]:
    """Decode a single canonical writer JSONL line; caller supplies bytes."""
    if type(line) is not bytes or not 1 < len(line) <= MAX_TARGET_LINE_BYTES:
        raise TargetEvidenceError("target JSONL line must be bounded bytes")
    if not line.endswith(b"\n") or b"\r" in line or b"\n" in line[:-1]:
        raise TargetEvidenceError("target JSONL requires exactly one final LF")
    try:
        obj = json.loads(
            line[:-1], object_pairs_hook=_unique_pairs,
            parse_constant=_forbidden_constant,
        )
        encoded = json.dumps(
            obj, sort_keys=True, separators=(",", ":"),
            ensure_ascii=True, allow_nan=False,
        ).encode("ascii")
    except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError) as exc:
        raise TargetEvidenceError("invalid canonical target JSONL") from exc
    if encoded != line[:-1] or type(obj) is not dict:
        raise TargetEvidenceError("noncanonical target JSONL object")
    return obj


def _feature_keys(batches: Sequence[RoutedOriginBatch], stage: str) -> tuple[FeatureIdentity, ...]:
    """Expected source keys in prediction order; no scoring values accessed."""
    stage = _stage(stage)
    if not batches:
        raise TargetEvidenceError("feature batch sequence must not be empty")
    identities: list[FeatureIdentity] = []
    prior_origin: datetime | None = None
    for routed in batches:
        if not isinstance(routed, RoutedOriginBatch) or routed.forecast_partition != stage:
            raise TargetEvidenceError("feature batch stage mismatch")
        origin = routed.batch.origin_utc
        if prior_origin is not None and origin <= prior_origin:
            raise TargetEvidenceError("feature origins must be strictly chronological")
        prior_origin = origin
        plan = build_forecast_plan(origin)
        for index, row in enumerate(routed.batch.rows):
            identities.append(FeatureIdentity(stage, origin, index + 1, plan.target_hours_utc[index]))
            if row.horizon != index + 1:
                raise TargetEvidenceError("feature horizon order mismatch")
    return tuple(identities)


def align_target_evidence(
    batches: Sequence[RoutedOriginBatch],
    records: Iterable[dict[str, object]],
    *,
    stage: str,
) -> tuple[TargetEvidence, ...]:
    """Keyed target join; no positional assumption or dropped scoring records."""
    expected = _feature_keys(batches, stage)
    required = set(expected)
    seen: dict[FeatureIdentity, TargetEvidence] = {}
    for raw in records:
        evidence = adapt_target_record(raw, stage=stage)
        if evidence.identity not in required:
            raise TargetEvidenceError("unexpected target evidence key")
        if evidence.identity in seen:
            raise TargetEvidenceError("duplicate target evidence key")
        seen[evidence.identity] = evidence
    if len(seen) != len(expected):
        raise TargetEvidenceError("missing target evidence for one or more feature keys")
    return tuple(seen[key] for key in expected)


def align_canonical_target_lines(
    batches: Sequence[RoutedOriginBatch],
    lines: Iterable[bytes],
    *,
    stage: str,
) -> tuple[TargetEvidence, ...]:
    """In-memory canonical JSONL decoding plus keyed alignment."""
    return align_target_evidence(
        batches, (decode_canonical_target_line(line) for line in lines), stage=stage
    )
