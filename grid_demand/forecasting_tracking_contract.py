"""WP-03.2B.4A REVIEW DRAFT: pure MLflow payload construction.

No file I/O, MLflow import, model fitting, genuine data access or tracking writes.
Takes only already-computed ValidationReport summary objects and strictly
allowlisted run descriptors. No predictions, target rows, feature rows, lineage,
source paths, or environment secrets enter the tracking payload.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import re
from typing import Any

from .forecasting_core import MODEL_VECTOR_COLUMNS, SOURCE_MODEL_INPUT_ALLOWLIST
from .forecasting_evaluation import ErrorMetrics, ValidationReport
from .forecasting_training import FIRST_SCHEDULED_VALIDATION_ORIGIN


class TrackingContractError(ValueError):
    """Rejected provenance, configuration, or aggregate-evaluation evidence."""


EXPECTED_GENUINE_FINGERPRINTS = {
    "bundle_manifest_sha256": "1a5cafda0a341763446ea5b18c5a0899989e2c8db1e0f0888ce5434ebeb192ff",
    "train_integrity_sha256": "0acd3b4e4a38a6be90d43e4b9f5c04706b8e0293fe56726498e08578e235d1f9",
    "validation_integrity_sha256": "d4e0ba8d12512ab936878f71eee42d5fdcbaecd18f5c2c73b32ae1ab23705907",
}
_ALLOWED_FAMILIES = frozenset({"naive_48", "naive_168", "ridge", "hgb"})
_ALLOWED_EVIDENCE = frozenset({"synthetic", "genuine_development"})
_ID = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,79}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")
_VERSION = re.compile(r"[A-Za-z0-9_.+-]{1,40}\Z")
_PARAMETERS = {
    "naive_48": frozenset({"lag_hours"}),
    "naive_168": frozenset({"lag_hours"}),
    "ridge": frozenset({"alpha"}),
    "hgb": frozenset({"max_iter", "learning_rate", "max_leaf_nodes", "random_state"}),
}


def _id(value: object, *, field: str) -> str:
    if type(value) is not str or not _ID.fullmatch(value):
        raise TrackingContractError(f"{field}: safe ASCII identifier required")
    if any(fragment in value.lower() for fragment in ("heldout", "held_out", "holdout")):
        raise TrackingContractError(f"{field}: held-out identifiers prohibited")
    return value


def _sha(value: object, *, field: str) -> str:
    if type(value) is not str or not _SHA.fullmatch(value):
        raise TrackingContractError(f"{field}: lowercase SHA-256 required")
    return value


def _version(value: object, *, field: str) -> str:
    if type(value) is not str or not _VERSION.fullmatch(value):
        raise TrackingContractError(f"{field}: safe version text required")
    return value


def _positive_count(value: object, *, field: str, allow_zero: bool = False) -> int:
    if type(value) is not int or value < (0 if allow_zero else 1):
        raise TrackingContractError(f"{field}: invalid count")
    return value


def canonical_bytes(value: object) -> bytes:
    """Canonical, strictly finite ASCII JSON for *approved summaries only*."""
    return (json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ) + "\n").encode("ascii")


@dataclass(frozen=True)
class DevelopmentProvenance:
    evidence_kind: str
    bundle_manifest_sha256: str
    train_integrity_sha256: str
    validation_integrity_sha256: str
    source_archives: tuple[tuple[str, str], ...]
    source_code_sha256: str
    python_version: str
    sklearn_version: str
    mlflow_version: str

    def __post_init__(self) -> None:
        if self.evidence_kind not in _ALLOWED_EVIDENCE:
            raise TrackingContractError("only synthetic or genuine development evidence allowed")
        for field in (
            "bundle_manifest_sha256", "train_integrity_sha256",
            "validation_integrity_sha256", "source_code_sha256",
        ):
            value = _sha(getattr(self, field), field=field)
            if self.evidence_kind == "genuine_development" and field in EXPECTED_GENUINE_FINGERPRINTS:
                if value != EXPECTED_GENUINE_FINGERPRINTS[field]:
                    raise TrackingContractError(f"{field}: not the accepted development fingerprint")
        if type(self.source_archives) is not tuple or not self.source_archives:
            raise TrackingContractError("source archive fingerprints required")
        names: set[str] = set()
        for name, digest in self.source_archives:
            _id(name, field="source_archive_name")
            _sha(digest, field="source_archive_sha256")
            if name in names:
                raise TrackingContractError("duplicate source archive name")
            names.add(name)
        if tuple(sorted(self.source_archives)) != self.source_archives:
            raise TrackingContractError("source archives must be ordered by name")
        for field in ("python_version", "sklearn_version", "mlflow_version"):
            _version(getattr(self, field), field=field)


@dataclass(frozen=True)
class CandidateRunSpec:
    identifier: str
    family: str
    parameters: tuple[tuple[str, int | float], ...]
    fit_rows: int | None
    fit_cutoff_utc: datetime | None
    excluded_nonscorable: int | None = None
    excluded_late_labels: int | None = None

    def __post_init__(self) -> None:
        _id(self.identifier, field="candidate_identifier")
        if self.family not in _ALLOWED_FAMILIES:
            raise TrackingContractError("unexpected candidate family")
        if type(self.parameters) is not tuple or tuple(sorted(self.parameters)) != self.parameters:
            raise TrackingContractError("ordered parameter tuples required")
        if {k for k, _ in self.parameters} != _PARAMETERS[self.family] or len(self.parameters) != len(_PARAMETERS[self.family]):
            raise TrackingContractError("parameters must match candidate family exact allowlist")
        for key, val in self.parameters:
            _id(key, field="parameter_name")
            if type(val) not in (int, float) or not math.isfinite(float(val)):
                raise TrackingContractError("only finite numerical hyperparameters allowed")
        params = dict(self.parameters)
        if self.family.startswith("naive"):
            if params["lag_hours"] != int(self.family.split("_")[1]):
                raise TrackingContractError("naive lag and candidate family differ")
            if any(x is not None for x in (
                self.fit_rows, self.fit_cutoff_utc,
                self.excluded_nonscorable, self.excluded_late_labels,
            )):
                raise TrackingContractError("naive baselines must not report model fitting")
        else:
            _positive_count(self.fit_rows, field="fit_rows")
            _positive_count(self.excluded_nonscorable, field="excluded_nonscorable", allow_zero=True)
            _positive_count(self.excluded_late_labels, field="excluded_late_labels", allow_zero=True)
            cutoff = FIRST_SCHEDULED_VALIDATION_ORIGIN - timedelta(hours=24)
            if self.fit_cutoff_utc != cutoff or self.fit_cutoff_utc.tzinfo != timezone.utc:
                raise TrackingContractError("unapproved initial development fitting cutoff")
            if self.family == "ridge" and params["alpha"] <= 0:
                raise TrackingContractError("invalid Ridge alpha")
            if self.family == "hgb" and (
                type(params["max_iter"]) is not int or params["max_iter"] <= 0
                or type(params["max_leaf_nodes"]) is not int or params["max_leaf_nodes"] < 2
                or not 0 < params["learning_rate"] <= 1
                or type(params["random_state"]) is not int
            ):
                raise TrackingContractError("invalid HGB parameters")


def _metric_row(row: ErrorMetrics, *, label: str) -> dict[str, Any]:
    if not isinstance(row, ErrorMetrics):
        raise TrackingContractError(f"{label}: expected ErrorMetrics")
    _positive_count(row.count, field=f"{label}.count", allow_zero=True)
    result = {"count": row.count, "mae": row.mae, "rmse": row.rmse, "mean_error": row.mean_error}
    if row.count == 0:
        if any(result[k] is not None for k in ("mae", "rmse", "mean_error")):
            raise TrackingContractError(f"{label}: metrics must be null for empty slice")
    else:
        for key in ("mae", "rmse", "mean_error"):
            value = result[key]
            if type(value) not in (int, float) or not math.isfinite(float(value)):
                raise TrackingContractError(f"{label}.{key}: finite metric required")
        if row.mae < 0 or row.rmse < 0:
            raise TrackingContractError(f"{label}: negative error magnitude")
    return result


def _validated_report(report: ValidationReport) -> dict[str, Any]:
    if not isinstance(report, ValidationReport):
        raise TrackingContractError("ValidationReport required")
    _positive_count(report.forecast_origins, field="forecast_origins")
    _positive_count(report.prediction_rows, field="prediction_rows")
    if report.prediction_rows != report.forecast_origins * 24:
        raise TrackingContractError("full 24-horizon prediction coverage required")
    _positive_count(report.scorable_rows, field="scorable_rows", allow_zero=True)
    _positive_count(report.nonscorable_rows, field="nonscorable_rows", allow_zero=True)
    if report.scorable_rows + report.nonscorable_rows != report.prediction_rows:
        raise TrackingContractError("target coverage does not sum to predictions")
    if not math.isclose(report.scoring_coverage, report.scorable_rows / report.prediction_rows, abs_tol=1e-12):
        raise TrackingContractError("scoring coverage mismatch")
    if report.scheduled_origins is not None:
        _positive_count(report.scheduled_origins, field="scheduled_origins")
        if report.scheduled_origins < report.forecast_origins:
            raise TrackingContractError("scheduled origins smaller than issued origins")
        if report.issuance_coverage is None or not math.isclose(
            report.issuance_coverage, report.forecast_origins / report.scheduled_origins, abs_tol=1e-12
        ):
            raise TrackingContractError("issuance coverage mismatch")
    elif report.issuance_coverage is not None:
        raise TrackingContractError("issuance coverage without schedule count")
    for field in ("scoring_key_sha256", "scoring_evidence_sha256"):
        _sha(getattr(report, field), field=field)
    overall = _metric_row(report.overall, label="overall")
    if overall["count"] != report.scorable_rows:
        raise TrackingContractError("overall scorable count mismatch")
    if len(report.by_horizon) != 24 or tuple(h for h, _ in report.by_horizon) != tuple(range(1, 25)):
        raise TrackingContractError("exact 24 ordered horizons required")
    if len(report.by_target_month) != 12 or tuple(m for m, _ in report.by_target_month) != tuple(range(1, 13)):
        raise TrackingContractError("exact 12 ordered target months required")
    horizons = [_metric_row(value, label=f"horizon_{h}") for h, value in report.by_horizon]
    months = [_metric_row(value, label=f"month_{m}") for m, value in report.by_target_month]
    if sum(x["count"] for x in horizons) != report.scorable_rows or sum(x["count"] for x in months) != report.scorable_rows:
        raise TrackingContractError("diagnostic scored counts do not reconcile")
    return {
        "forecast_origins": report.forecast_origins,
        "prediction_rows": report.prediction_rows,
        "scorable_rows": report.scorable_rows,
        "nonscorable_rows": report.nonscorable_rows,
        "scoring_coverage": report.scoring_coverage,
        "scheduled_origins": report.scheduled_origins,
        "issuance_coverage": report.issuance_coverage,
        "overall": overall,
        "by_horizon": [{"horizon": i + 1, **r} for i, r in enumerate(horizons)],
        "by_target_month": [{"target_month_utc": i + 1, **r} for i, r in enumerate(months)],
        "scoring_key_sha256": report.scoring_key_sha256,
        "scoring_evidence_sha256": report.scoring_evidence_sha256,
    }


@dataclass(frozen=True)
class TrackingPayload:
    candidate_id: str
    params: tuple[tuple[str, str], ...]
    metrics: tuple[tuple[str, float], ...]
    tags: tuple[tuple[str, str], ...]
    artifacts: tuple[tuple[str, bytes], ...]
    config_sha256: str


def prepare_tracking_payload(
    candidate: CandidateRunSpec,
    provenance: DevelopmentProvenance,
    report: ValidationReport,
) -> TrackingPayload:
    """Pure, deterministic projection: only explicit summary metadata gets logged."""
    if not isinstance(candidate, CandidateRunSpec) or not isinstance(provenance, DevelopmentProvenance):
        raise TrackingContractError("candidate and provenance must be validated contracts")
    evaluation = _validated_report(report)
    config = {
        "contract_version": "wp-03-mlflow-review-v1",
        "candidate_id": candidate.identifier,
        "candidate_family": candidate.family,
        "candidate_parameters": dict(candidate.parameters),
        "fit_rows": candidate.fit_rows,
        "fit_cutoff_utc": None if candidate.fit_cutoff_utc is None else candidate.fit_cutoff_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "excluded_nonscorable": candidate.excluded_nonscorable,
        "excluded_late_labels": candidate.excluded_late_labels,
        "evidence_kind": provenance.evidence_kind,
        "dataset": {
            "schema_version": "forecast-dataset-v1",
            "bundle_manifest_sha256": provenance.bundle_manifest_sha256,
            "train_integrity_sha256": provenance.train_integrity_sha256,
            "validation_integrity_sha256": provenance.validation_integrity_sha256,
        },
        "code": {
            "source_code_sha256": provenance.source_code_sha256,
            "source_archives": dict(provenance.source_archives),
            "feature_allowlist": list(SOURCE_MODEL_INPUT_ALLOWLIST),
            "model_vector_columns": list(MODEL_VECTOR_COLUMNS),
        },
        "environment": {
            "python": provenance.python_version,
            "scikit_learn": provenance.sklearn_version,
            "mlflow": provenance.mlflow_version,
        },
        "evaluation_protocol": "fixed_fit_first_scheduled_validation_origin_minus_24h",
        "model_artifact_status": "deferred_not_authorized",
        "protocol_freeze_status": "not_frozen",
    }
    config_sha = hashlib.sha256(canonical_bytes(config)).hexdigest()
    metrics = {
        "validation_mae": evaluation["overall"]["mae"],
        "validation_rmse": evaluation["overall"]["rmse"],
        "validation_mean_error": evaluation["overall"]["mean_error"],
        "validation_scoring_coverage": evaluation["scoring_coverage"],
        "validation_issuance_origins": float(evaluation["forecast_origins"]),
        "validation_predictions": float(evaluation["prediction_rows"]),
        "validation_scorable_targets": float(evaluation["scorable_rows"]),
        "validation_nonscorable_targets": float(evaluation["nonscorable_rows"]),
    }
    if evaluation["issuance_coverage"] is not None:
        metrics["validation_issuance_coverage"] = evaluation["issuance_coverage"]
    if any(value is None for value in metrics.values()):
        raise TrackingContractError("cannot log unscorable candidate performance")
    params = {f"hp_{k}": str(v) for k, v in candidate.parameters}
    params.update({
        "candidate_family": candidate.family,
        "fit_rows": "none" if candidate.fit_rows is None else str(candidate.fit_rows),
        "model_vector_schema_sha256": hashlib.sha256(canonical_bytes(list(MODEL_VECTOR_COLUMNS))).hexdigest(),
    })
    tags = {
        "candidate_id": candidate.identifier,
        "evidence_kind": provenance.evidence_kind,
        "evaluation_partition": "validation",
        "tracking_contract": "wp-03-mlflow-review-v1",
        "protocol_freeze": "not_frozen",
        "raw_data_logged": "false",
        "config_sha256": config_sha,
    }
    artifacts = {
        "run-configuration.json": canonical_bytes(config),
        "validation-diagnostics.json": canonical_bytes(evaluation),
    }
    payload = TrackingPayload(
        candidate_id=candidate.identifier,
        params=tuple(sorted(params.items())),
        metrics=tuple(sorted((key, float(value)) for key, value in metrics.items())),
        tags=tuple(sorted(tags.items())),
        artifacts=tuple(sorted(artifacts.items())),
        config_sha256=config_sha,
    )
    validate_tracking_payload(payload)
    return payload


def validate_tracking_payload(payload: TrackingPayload) -> None:
    """Recheck the final logging boundary even for manually constructed payloads.

    A review-draft schema guard, not a security boundary against arbitrary
    malicious Python code in the same process.
    """
    if not isinstance(payload, TrackingPayload):
        raise TrackingContractError("TrackingPayload required")
    _id(payload.candidate_id, field="candidate_id")
    _sha(payload.config_sha256, field="config_sha256")
    tags = dict(payload.tags)
    if (len(tags) != len(payload.tags) or set(tags) != {
        "candidate_id", "evidence_kind", "evaluation_partition",
        "tracking_contract", "protocol_freeze", "raw_data_logged", "config_sha256",
    } or tags["candidate_id"] != payload.candidate_id
        or tags["evidence_kind"] not in _ALLOWED_EVIDENCE
        or tags["evaluation_partition"] != "validation"
        or tags["tracking_contract"] != "wp-03-mlflow-review-v1"
        or tags["protocol_freeze"] != "not_frozen"
        or tags["raw_data_logged"] != "false"
        or tags["config_sha256"] != payload.config_sha256):
        raise TrackingContractError("MLflow tracking tag contract mismatch")
    params = dict(payload.params)
    if (len(params) != len(payload.params) or
        not {"candidate_family", "fit_rows", "model_vector_schema_sha256"} <= set(params) or
        not set(params) <= {"candidate_family", "fit_rows", "model_vector_schema_sha256",
                               "hp_lag_hours", "hp_alpha", "hp_max_iter", "hp_learning_rate",
                               "hp_max_leaf_nodes", "hp_random_state"} or
        params["candidate_family"] not in _ALLOWED_FAMILIES):
        raise TrackingContractError("MLflow parameter allowlist mismatch")
    _sha(params["model_vector_schema_sha256"], field="model_vector_schema_sha256")
    metrics = dict(payload.metrics)
    mandatory = {
        "validation_mae", "validation_rmse", "validation_mean_error",
        "validation_scoring_coverage", "validation_issuance_origins",
        "validation_predictions", "validation_scorable_targets",
        "validation_nonscorable_targets",
    }
    if (len(metrics) != len(payload.metrics) or
        not mandatory <= set(metrics) or
        not set(metrics) <= mandatory | {"validation_issuance_coverage"} or
        any(type(v) not in (float, int) or not math.isfinite(float(v))
            for v in metrics.values())):
        raise TrackingContractError("MLflow aggregate metric allowlist mismatch")
    artifacts = dict(payload.artifacts)
    if len(artifacts) != len(payload.artifacts) or set(artifacts) != {
        "run-configuration.json", "validation-diagnostics.json"
    }:
        raise TrackingContractError("MLflow summary artifact allowlist mismatch")
    decoded: dict[str, dict[str, Any]] = {}
    for name, contents in artifacts.items():
        if type(contents) is not bytes or len(contents) > 131072:
            raise TrackingContractError("MLflow artifact content exceeds bounds")
        try:
            record = json.loads(contents)
            if type(record) is not dict or canonical_bytes(record) != contents:
                raise ValueError("noncanonical JSON")
        except (ValueError, TypeError, UnicodeError, OverflowError, RecursionError) as exc:
            raise TrackingContractError("MLflow artifacts must contain canonical JSON object") from exc
        decoded[name] = record
    config = decoded["run-configuration.json"]
    diagnostics = decoded["validation-diagnostics.json"]
    if set(config) != {
        "contract_version", "candidate_id", "candidate_family", "candidate_parameters",
        "fit_rows", "fit_cutoff_utc", "excluded_nonscorable", "excluded_late_labels",
        "evidence_kind", "dataset", "code", "environment", "evaluation_protocol",
        "model_artifact_status", "protocol_freeze_status",
    } or (config["candidate_id"] != payload.candidate_id or
        config["candidate_family"] != params["candidate_family"] or
        config["evidence_kind"] != tags["evidence_kind"] or
        config["model_artifact_status"] != "deferred_not_authorized" or
        config["protocol_freeze_status"] != "not_frozen"):
        raise TrackingContractError("unexpected run configuration fields or claims")
    if set(config["dataset"]) != {
        "schema_version", "bundle_manifest_sha256", "train_integrity_sha256",
        "validation_integrity_sha256"
    } or set(config["code"]) != {
        "source_code_sha256", "source_archives", "feature_allowlist", "model_vector_columns"
    } or set(config["environment"]) != {"python", "scikit_learn", "mlflow"}:
        raise TrackingContractError("unexpected provenance structure")
    if set(diagnostics) != {
        "forecast_origins", "prediction_rows", "scorable_rows", "nonscorable_rows",
        "scoring_coverage", "scheduled_origins", "issuance_coverage", "overall",
        "by_horizon", "by_target_month", "scoring_key_sha256", "scoring_evidence_sha256",
    }:
        raise TrackingContractError("unexpected diagnostics structure")
    if hashlib.sha256(artifacts["run-configuration.json"]).hexdigest() != payload.config_sha256:
        raise TrackingContractError("configuration digest does not match artifact bytes")
    if config["code"]["feature_allowlist"] != list(SOURCE_MODEL_INPUT_ALLOWLIST) or \
       config["code"]["model_vector_columns"] != list(MODEL_VECTOR_COLUMNS):
        raise TrackingContractError("unexpected model-feature projection")
    expected_projection_digest = hashlib.sha256(canonical_bytes(list(MODEL_VECTOR_COLUMNS))).hexdigest()
    if params["model_vector_schema_sha256"] != expected_projection_digest:
        raise TrackingContractError("model projection digest does not match accepted schema")
    matched_metrics = {
        "validation_mae": diagnostics["overall"]["mae"],
        "validation_rmse": diagnostics["overall"]["rmse"],
        "validation_mean_error": diagnostics["overall"]["mean_error"],
        "validation_scoring_coverage": diagnostics["scoring_coverage"],
        "validation_issuance_origins": diagnostics["forecast_origins"],
        "validation_predictions": diagnostics["prediction_rows"],
        "validation_scorable_targets": diagnostics["scorable_rows"],
        "validation_nonscorable_targets": diagnostics["nonscorable_rows"],
    }
    if diagnostics["issuance_coverage"] is not None:
        matched_metrics["validation_issuance_coverage"] = diagnostics["issuance_coverage"]
    if set(matched_metrics) != set(metrics) or any(
        actual is None or not math.isclose(float(actual), float(metrics[key]), abs_tol=1e-12)
        for key, actual in matched_metrics.items()
    ):
        raise TrackingContractError("logged metrics do not match diagnostic artifact")
