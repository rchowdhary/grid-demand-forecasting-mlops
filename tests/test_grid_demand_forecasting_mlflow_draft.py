"""WP-03.2B.4A synthetic fake-client tests; no real MLflow writes or model fitting.

The future B.4B verification may test isolated real SQLite MLflow persistence,
only with explicit authorization and an external empty scratch directory.
"""

from pathlib import Path
from types import SimpleNamespace
from datetime import datetime, timezone
from dataclasses import replace

import pytest

from grid_demand.forecasting_mlflow import (
    LocalTrackingError,
    LocalTrackingSession,
    initialize_local_tracking,
    record_candidate_tracking_payload,
    validate_new_tracking_root,
)
from grid_demand.forecasting_tracking_contract import (
    CandidateRunSpec, DevelopmentProvenance, TrackingContractError,
    TrackingPayload, prepare_tracking_payload,
)
from grid_demand.forecasting_evaluation import ErrorMetrics, ValidationReport


class FakeClient:
    def __init__(self, *, fail_at=None):
        self.calls = []
        self.fail_at = fail_at

    def _record(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        if name == self.fail_at:
            raise RuntimeError("simulated tracking write failure")

    def create_run(self, experiment_id, tags):
        self._record("create_run", experiment_id, tags=tags)
        return SimpleNamespace(info=SimpleNamespace(run_id="synthetic-run-id"))

    def log_param(self, *args):
        self._record("log_param", *args)

    def log_metric(self, *args):
        self._record("log_metric", *args)

    def log_artifact(self, *args, **kwargs):
        name = Path(args[1]).name
        self._record("log_artifact", args[0], name, **kwargs)

    def set_terminated(self, *args, **kwargs):
        self._record("set_terminated", *args, **kwargs)


def payload():
    candidate = CandidateRunSpec(
        "synthetic_ridge", "ridge", (("alpha", 1.0),),
        700, datetime(2023, 12, 31, tzinfo=timezone.utc), 5, 4,
    )
    provenance = DevelopmentProvenance(
        evidence_kind="synthetic", bundle_manifest_sha256="1" * 64,
        train_integrity_sha256="2" * 64,
        validation_integrity_sha256="3" * 64,
        source_archives=(("B1.zip", "1" * 64),),
        source_code_sha256="0" * 64,
        python_version="3.12.9", sklearn_version="1.9.1", mlflow_version="3.18.0",
    )
    report = ValidationReport(
        1, 24, 24, 0, 1.0,
        ErrorMetrics(24, 10.0, 12.0, -2.0),
        tuple((h, ErrorMetrics(1, 10.0, 12.0, -2.0)) for h in range(1, 25)),
        tuple((m, ErrorMetrics(24, 10.0, 12.0, -2.0) if m == 1 else ErrorMetrics(0, None, None, None)) for m in range(1, 13)),
        1, 1.0, "1" * 64, "2" * 64,
    )
    return prepare_tracking_payload(candidate, provenance, report)


def test_path_preflight_refuses_protected_source_and_existing_root(tmp_path):
    protected = tmp_path / "protected-repo"
    protected.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    result = validate_new_tracking_root(external, "wp03-mlflow-synthetic", protected_roots=(protected,))
    assert result == external / "wp03-mlflow-synthetic"
    result.mkdir()
    with pytest.raises(LocalTrackingError, match="must not exist"):
        validate_new_tracking_root(external, "wp03-mlflow-synthetic", protected_roots=(protected,))
    with pytest.raises(LocalTrackingError, match="overlaps"):
        validate_new_tracking_root(protected, "wp03-mlflow-synthetic", protected_roots=(protected,))


def test_explicit_write_authorization_is_required_before_import(tmp_path):
    with pytest.raises(LocalTrackingError, match="separate explicit authorization"):
        initialize_local_tracking(external_parent=tmp_path, root_name="wp03-mlflow-new",
                                  protected_roots=(tmp_path / "repository",))
    assert not (tmp_path / "wp03-mlflow-new").exists()


def test_future_local_recorder_with_fake_client(tmp_path):
    client = FakeClient()
    session = LocalTrackingSession(client, "synthetic-exp", tmp_path)
    run_id = record_candidate_tracking_payload(session, payload())
    assert run_id == "synthetic-run-id"
    names = [call[0] for call in client.calls]
    assert names.count("create_run") == 1
    assert names.count("log_param") >= 1
    assert names.count("log_metric") >= 1
    assert names.count("log_artifact") == 2
    assert client.calls[-1][2]["status"] == "FINISHED"
    assert not list(tmp_path.glob("wp03-run-*"))


def test_recorder_marks_failed_run_on_logging_error(tmp_path):
    client = FakeClient(fail_at="log_metric")
    session = LocalTrackingSession(client, "synthetic-exp", tmp_path)
    with pytest.raises(RuntimeError, match="simulated tracking"):
        record_candidate_tracking_payload(session, payload())
    assert client.calls[-1][2]["status"] == "FAILED"


def test_recorder_rejects_unapproved_artifacts_without_writes(tmp_path):
    client = FakeClient()
    wrong = replace(payload(), artifacts=(("raw-targets.jsonl", b"something"),))
    with pytest.raises(TrackingContractError, match="summary artifact allowlist"):
        record_candidate_tracking_payload(LocalTrackingSession(client, "exp", tmp_path), wrong)
    assert not client.calls
