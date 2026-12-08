"""Exclusive, bounded local evidence I/O and semantic verification.

Assumes a trusted local filesystem without concurrent hostile writers. Hashes
establish consistency, not authenticity or protection against full replacement.
"""
import hashlib
import json
import os
from pathlib import Path
import stat
from datetime import datetime
from .pipeline_contract import PipelineConfig, PipelineError, RUN_PATTERN, STAGES
from .pipeline_verification import verify

ARTIFACTS = ("request.json", "forecast.json", "verification.json")
SOURCE_NAMES = ("grid_demand/__init__.py", "grid_demand/forecast_contract.py",
                "grid_demand/forecasting_core.py", "grid_demand/serving_contract.py",
                "grid_demand/serving_features.py", "grid_demand/serving_predictor.py",
                "grid_demand/pipeline_contract.py", "grid_demand/pipeline_fixture.py",
                "grid_demand/pipeline_verification.py", "grid_demand/pipeline_evidence.py",
                "grid_demand/pipeline.py", "scripts/run_forecast_pipeline.py")
LIMIT = 1_000_000


def safe(path, directory=False):
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts:
        raise PipelineError("UNSAFE_PATH")
    for item in (*reversed(path.parents), path):
        st = item.lstat()
        is_directory = item != path or directory
        expected = stat.S_ISDIR if is_directory else stat.S_ISREG
        if (not expected(st.st_mode) or stat.S_ISLNK(st.st_mode)
                or getattr(st, "st_file_attributes", 0) & 0x400
                or (not is_directory and st.st_nlink != 1)):
            raise PipelineError("UNSAFE_PATH")
    return st


def validate_root(root):
    PipelineConfig(root).validate()
    safe(root, directory=True)
    # A dedicated evidence root must also be outside any Git worktree.
    for ancestor in (root, *root.parents):
        try:
            (ancestor / ".git").lstat()
        except FileNotFoundError:
            continue
        raise PipelineError("UNSAFE_OUTPUT_ROOT")
    code_root = Path(__file__).absolute().parent.parent
    resolved = root.resolve(strict=True)
    code_root = code_root.resolve(strict=True)
    if resolved == code_root or resolved.is_relative_to(code_root) or code_root.is_relative_to(resolved):
        raise PipelineError("UNSAFE_OUTPUT_ROOT")


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                       allow_nan=False) + "\n").encode("ascii")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    st = safe(path)
    if st.st_size > LIMIT:
        raise PipelineError("EVIDENCE_TOO_LARGE")
    with path.open("rb") as f:
        raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT or len(raw) != st.st_size:
        raise PipelineError("EVIDENCE_SIZE_MISMATCH")
    return raw


def write(run, name, obj):
    if name not in (*ARTIFACTS, "manifest.json", "failure.json"):
        raise PipelineError("INVALID_ARTIFACT_NAME")
    safe(run, directory=True)
    raw = encoded(obj)
    if len(raw) > LIMIT:
        raise PipelineError("EVIDENCE_TOO_LARGE")
    with (run / name).open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    if read(run / name) != raw:
        raise PipelineError("EVIDENCE_WRITE_MISMATCH")
    return {"sha256": sha(raw), "bytes": len(raw)}


def decode(raw):
    try:
        obj = json.loads(raw)
        if encoded(obj) != raw:
            raise ValueError("noncanonical")
        return obj
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise PipelineError("INVALID_EVIDENCE_JSON") from None


def fingerprints():
    root = Path(__file__).absolute().parent.parent
    return {name: sha(read(root / name)) for name in SOURCE_NAMES}


def inspect_artifacts(run, records):
    if type(records) is not dict or set(records) != set(ARTIFACTS):
        raise PipelineError("INVALID_ARTIFACT_INVENTORY")
    values = []
    for name in ARTIFACTS:
        raw = read(run / name)
        if records[name] != {"sha256": sha(raw), "bytes": len(raw)}:
            raise PipelineError("ARTIFACT_INTEGRITY_FAILED")
        values.append(decode(raw))
    if encoded(verify(values[0], values[1])) != encoded(values[2]):
        raise PipelineError("VERIFICATION_RECORD_MISMATCH")


def check_run(run):
    """Verify a finalized success against exact files, oracle and current source."""
    if not isinstance(run, Path) or not RUN_PATTERN.fullmatch(run.name):
        raise PipelineError("INVALID_RUN_ID")
    validate_root(run.parent)
    safe(run, directory=True)
    if {p.name for p in run.iterdir()} != set(ARTIFACTS) | {"manifest.json"}:
        raise PipelineError("INVALID_RUN_INVENTORY")
    manifest = decode(read(run / "manifest.json"))
    keys = {"schema_version", "status", "run_id", "configuration", "python_version", "sources", "artifacts", "stages"}
    if (type(manifest) is not dict or set(manifest) != keys
            or manifest["schema_version"] != "v1" or manifest["status"] != "SUCCEEDED"
            or manifest["run_id"] != run.name
            or manifest["configuration"] != PipelineConfig(run.parent).identity()
            or type(manifest["python_version"]) is not str or not manifest["python_version"]
            or manifest["sources"] != fingerprints()):
        raise PipelineError("INVALID_MANIFEST")
    stages = manifest["stages"]
    if type(stages) is not list or len(stages) != len(STAGES):
        raise PipelineError("INVALID_STAGE_RECORDS")
    for stage, expected in zip(stages, STAGES, strict=True):
        if (type(stage) is not dict or set(stage) != {"stage", "status", "started_utc", "ended_utc", "duration_ns"}
                or stage["stage"] != expected or stage["status"] != "SUCCEEDED"
                or type(stage["duration_ns"]) is not int or stage["duration_ns"] < 0):
            raise PipelineError("INVALID_STAGE_RECORDS")
        try:
            for key in ("started_utc", "ended_utc"):
                value = stage[key]
                if type(value) is not str or not value.endswith("Z"):
                    raise ValueError()
                dt = datetime.fromisoformat(value)
                if dt.isoformat(timespec="microseconds").replace("+00:00", "Z") != value:
                    raise ValueError()
        except (ValueError, TypeError):
            raise PipelineError("INVALID_STAGE_RECORDS") from None
    inspect_artifacts(run, manifest["artifacts"])
    return manifest
