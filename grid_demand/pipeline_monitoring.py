"""Opt-in adapter for the accepted synthetic-only pipeline, with no evidence writes."""
import re
import time
from pathlib import Path
from .operational_monitoring import STAGES, best_effort, new_id, note_gap, valid_time


def _dependencies():
    from .pipeline import run_pipeline, RunFailed
    from . import pipeline_evidence
    return run_pipeline, RunFailed, pipeline_evidence


def _run_id(run):
    if not isinstance(run, Path) or not re.fullmatch(r"run-[0-9a-f]{32}", run.name):
        raise ValueError("INVALID_MONITORING_RUN")
    return run.name


def _stage_records(rows, expected):
    if type(rows) is not list or len(rows) != len(expected):
        raise ValueError("INVALID_MONITORING_STAGES")
    for row, stage in zip(rows, expected, strict=True):
        if (type(row) is not dict or set(row) != {"stage", "status", "started_utc", "ended_utc", "duration_ns"}
                or row["stage"] != stage or row["status"] != "SUCCEEDED"
                or type(row["duration_ns"]) is not int or not 0 <= row["duration_ns"] <= 2**63-1
                or not valid_time(row["started_utc"]) or not valid_time(row["ended_utc"])):
            raise ValueError("INVALID_MONITORING_STAGE")
    return rows


def _failure_records(evidence, run, stage):
    # Accepted check_run verifies successful runs only. For failure telemetry,
    # validate the canonical failure record structurally, not as a success manifest.
    evidence.validate_root(run.parent)
    evidence.safe(run, directory=True)
    obj = evidence.decode(evidence.read(run / "failure.json"))
    if (type(obj) is not dict or set(obj) != {"schema_version", "status", "run_id", "failed_stage", "code", "completed_stages", "failed_utc"}
            or obj["schema_version"] != "v1" or obj["status"] != "FAILED" or obj["run_id"] != _run_id(run)
            or obj["failed_stage"] != stage or obj["code"] != "PIPELINE_STAGE_FAILED" or not valid_time(obj["failed_utc"])):
        raise ValueError("INVALID_MONITORING_FAILURE")
    return _stage_records(obj["completed_stages"], STAGES[:STAGES.index(stage)])


def _emit(collector, execution_id, operation, outcome, *, provenance="SYNTHETIC_FIXTURE", **fields):
    best_effort(collector, execution_id=execution_id, component="pipeline", operation=operation,
                outcome=outcome, execution_mode="SYNTHETIC_REFERENCE", input_provenance=provenance, **fields)


def _emit_stages(collector, run_id, rows, *, provenance="SYNTHETIC_FIXTURE"):
    for row in rows:
        _emit(collector, run_id, "stage", "SUCCESS", stage=row["stage"], duration_ns=row["duration_ns"], timestamp_utc=row["ended_utc"], provenance=provenance)


def run_monitored_pipeline(config, collector):
    """Run unchanged pipeline; report only new execution. Never modify run artifacts.

    Terminal duration covers original run_pipeline call, not subsequent monitoring
    verification. P05 duration retains original pre-manifest-write semantics.
    """
    run_pipeline, RunFailed, evidence = _dependencies()
    try:
        attempt_id, tick = new_id(), time.monotonic_ns()
    except Exception:
        note_gap(collector, error=True)
        return run_pipeline(config)
    try:
        run = run_pipeline(config)
    except RunFailed as exc:
        try:
            duration = time.monotonic_ns() - tick
            stage = exc.stage
            if stage not in STAGES:
                raise ValueError("INVALID_MONITORING_STAGE")
            execution_id = attempt_id if exc.run is None else _run_id(exc.run)
            provenance = "SYNTHETIC_FIXTURE" if stage in STAGES[2:] else "UNVERIFIED"
            if exc.run is not None:
                try:
                    rows = _failure_records(evidence, exc.run, stage)
                except Exception:
                    note_gap(collector)
                else:
                    _emit_stages(collector, execution_id, rows, provenance=provenance)
                _emit(collector, execution_id, "stage", "EXECUTION_FAILURE", stage=stage, error_category="PIPELINE_STAGE_FAILED", provenance=provenance)
            _emit(collector, execution_id, "pipeline", "EXECUTION_FAILURE", stage=stage,
                  duration_ns=duration, error_category="PIPELINE_STAGE_FAILED", provenance=provenance)
        except Exception:
            note_gap(collector, error=True)
        raise
    except Exception:
        try:
            _emit(collector, attempt_id, "pipeline", "EXECUTION_FAILURE", duration_ns=time.monotonic_ns()-tick, error_category="PIPELINE_EXCEPTION", provenance="UNVERIFIED")
        except Exception:
            note_gap(collector, error=True)
        raise
    run_id = attempt_id
    duration = None
    try:
        duration = time.monotonic_ns() - tick
        run_id = _run_id(run)
        manifest = evidence.check_run(run)
        if manifest["run_id"] != run_id or manifest["status"] != "SUCCEEDED":
            raise ValueError("INVALID_MONITORING_MANIFEST")
        rows = _stage_records(manifest["stages"], STAGES)
    except Exception:
        note_gap(collector)
        _emit(collector, run_id, "pipeline", "EVIDENCE_UNAVAILABLE", duration_ns=duration, error_category="EVIDENCE_UNAVAILABLE", provenance="UNVERIFIED")
    else:
        _emit_stages(collector, run_id, rows)
        _emit(collector, run_id, "pipeline", "SUCCESS", duration_ns=duration)
    return run
