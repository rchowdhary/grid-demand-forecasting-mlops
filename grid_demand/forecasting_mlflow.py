"""WP-03.2B.4A REVIEW DRAFT: explicit local-only MLflow recorder.

Importing this module has no side effects, file writes, environment changes,
network activity, experiment creation, or model fitting. The future caller
MUST separately authorize local writes and provide protected paths.

No model serialization, MLflow autologging, cloud tracker or registries.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Sequence

from .forecasting_tracking_contract import TrackingPayload, validate_tracking_payload


class LocalTrackingError(ValueError):
    """Local-only tracking safety or persistence violation."""


_EXPERIMENT = "grid-demand-forecast-validation-v1"
_ROOT_NAME = re.compile(r"wp03-mlflow-[a-z0-9][a-z0-9-]{0,40}\Z")


def _is_link(path: Path) -> bool:
    return path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction())


def validate_new_tracking_root(
    external_parent: Path,
    root_name: str,
    *,
    protected_roots: Sequence[Path],
) -> Path:
    """Pure path preflight; no MLflow import or file system modification.

    The authorized caller must explicitly supply a local existing parent,
    a *new* root basename and all protected dataset/repository roots.
    """
    if type(root_name) is not str or not _ROOT_NAME.fullmatch(root_name):
        raise LocalTrackingError("tracking root basename violates allowlist")
    if not isinstance(external_parent, Path) or not external_parent.is_absolute():
        raise LocalTrackingError("absolute external tracking parent required")
    if os.name == "nt" and str(external_parent).startswith("\\\\"):
        raise LocalTrackingError("UNC/network paths are not authorized")
    if not external_parent.is_dir() or _is_link(external_parent):
        raise LocalTrackingError("external parent must be existing plain directory")
    if not protected_roots:
        raise LocalTrackingError("protected roots must be supplied explicitly")
    parent = external_parent.resolve(strict=True)
    for ancestor in (parent, *parent.parents):
        if _is_link(ancestor):
            raise LocalTrackingError("linked or junction ancestor is prohibited")
    root = parent / root_name
    if root.exists() or _is_link(root):
        raise LocalTrackingError("tracking root must not exist; never overwrite previous runs")
    for protected in protected_roots:
        if not isinstance(protected, Path) or not protected.is_absolute():
            raise LocalTrackingError("absolute protected roots required")
        p = protected.resolve(strict=False)
        if root == p or root.is_relative_to(p) or p.is_relative_to(root):
            raise LocalTrackingError("tracking directory overlaps a protected root")
    return root


@dataclass(frozen=True)
class LocalTrackingSession:
    client: Any
    experiment_id: str
    tracking_root: Path


def initialize_local_tracking(
    *,
    external_parent: Path,
    root_name: str,
    protected_roots: Sequence[Path],
    explicitly_authorized_writes: bool = False,
) -> LocalTrackingSession:
    """Future separately authorized external-only creation; NOT called at B.4A.

    Requires telemetry opt-out pre-set by the invoking process before import.
    MLflow backend and artifact URIs are *explicitly local*. No global
    mlflow.set_tracking_uri(), MLflow server, autologging, or remote registry.
    """
    if explicitly_authorized_writes is not True:
        raise LocalTrackingError("separate explicit authorization for MLflow writes required")
    if not any(os.environ.get(key, "").lower() in ("true", "1") for key in (
        "MLFLOW_DISABLE_TELEMETRY", "DO_NOT_TRACK"
    )):
        raise LocalTrackingError("opt out of MLflow telemetry before importing MLflow")
    root = validate_new_tracking_root(external_parent, root_name, protected_roots=protected_roots)
    try:
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        raise LocalTrackingError("MLflow must already be installed; no implicit installation") from exc
    # A fresh, isolated directory is created only after safety checks. MLflow
    # SQLite backend and local artifact store are both strictly under root.
    root.mkdir(mode=0o700, exist_ok=False)
    artifacts = root / "artifacts"
    artifacts.mkdir(mode=0o700, exist_ok=False)
    db_uri = "sqlite:///" + (root / "tracking.sqlite").as_posix()
    client = MlflowClient(tracking_uri=db_uri)
    experiment_id = client.create_experiment(_EXPERIMENT, artifact_location=artifacts.as_uri())
    return LocalTrackingSession(client, experiment_id, root)


def record_candidate_tracking_payload(
    session: LocalTrackingSession,
    payload: TrackingPayload,
) -> str:
    """Explicitly persist sanitized *summary-only* run metadata.

    Model artifacts and raw values are never accepted. The caller must already
    have an authorized local session; passing an arbitrary remote client is
    outside this function's security contract.
    """
    if not isinstance(session, LocalTrackingSession) or not isinstance(payload, TrackingPayload):
        raise LocalTrackingError("local session and validated tracking payload required")
    validate_tracking_payload(payload)
    if not session.tracking_root.is_dir():
        raise LocalTrackingError("tracking root missing")
    if {name for name, _ in payload.artifacts} != {"run-configuration.json", "validation-diagnostics.json"}:
        raise LocalTrackingError("unexpected artifact names")
    client = session.client
    run = client.create_run(session.experiment_id, tags={**dict(payload.tags), "mlflow.runName": payload.candidate_id})
    run_id = run.info.run_id
    try:
        for key, value in payload.params:
            client.log_param(run_id, key, value)
        for key, value in payload.metrics:
            client.log_metric(run_id, key, float(value))
        # Never accept arbitrary artifact paths; write only prevalidated JSON.
        with tempfile.TemporaryDirectory(prefix="wp03-run-", dir=session.tracking_root) as temp:
            for basename, contents in payload.artifacts:
                if not isinstance(contents, bytes) or len(contents) > 131072:
                    raise LocalTrackingError("summary artifact is not bounded JSON bytes")
                path = Path(temp) / basename
                with path.open("xb") as handle:
                    handle.write(contents)
                client.log_artifact(run_id, str(path), artifact_path="summaries")
        client.set_terminated(run_id, status="FINISHED")
    except BaseException:
        try:
            client.set_terminated(run_id, status="FAILED")
        except Exception:
            pass
        raise
    return run_id
