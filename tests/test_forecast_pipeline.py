"""Acceptance tests; native execution must use actual serving source."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

import pytest

from grid_demand import pipeline, pipeline_evidence as evidence
from grid_demand.pipeline_contract import PipelineConfig, PipelineError, ROOT_NAME, STAGES
from grid_demand.pipeline_fixture import make_request
from grid_demand.pipeline_verification import verify
from grid_demand.serving_predictor import forecast, SyntheticWeeklyNaive


@pytest.fixture
def root(tmp_path):
    result = tmp_path / ROOT_NAME
    result.mkdir()
    return result


def test_fixture_and_actual_facade():
    request = make_request()
    result = forecast(request, SyntheticWeeklyNaive())
    assert verify(request, result)["horizons_verified"] == 24
    assert len(request["observations"]) == 48


def test_end_to_end_and_reproducibility(root):
    a = pipeline.run_pipeline(PipelineConfig(root))
    before = {p.name: p.read_bytes() for p in a.iterdir()}
    b = pipeline.run_pipeline(PipelineConfig(root))
    assert a != b
    assert {p.name: p.read_bytes() for p in a.iterdir()} == before
    for name in evidence.ARTIFACTS:
        assert (a / name).read_bytes() == (b / name).read_bytes()
    for run in (a, b):
        m = evidence.check_run(run)
        assert [x["stage"] for x in m["stages"]] == list(STAGES)
        assert all(x["status"] == "SUCCEEDED" for x in m["stages"])
        assert set(m["sources"]) == set(evidence.SOURCE_NAMES)


@pytest.mark.parametrize("field,value", [("execution_mode", "genuine"), ("origin_utc", "2025-01-01T00:00:00Z"), ("origin_utc", None), ("output_root", Path("relative"))])
def test_invalid_configuration(root, field, value):
    args = {"output_root": root}
    args[field] = value
    with pytest.raises(pipeline.RunFailed) as err:
        pipeline.run_pipeline(PipelineConfig(**args))
    assert err.value.stage == "P01" and err.value.run is None
    assert not list(root.iterdir())


def test_missing_root(root):
    root.rmdir()
    with pytest.raises(pipeline.RunFailed):
        pipeline.run_pipeline(PipelineConfig(root))
    assert not root.exists()


def test_existing_run_collision(root, monkeypatch):
    ident = uuid.UUID(int=1)
    run = root / ("run-" + ident.hex)
    run.mkdir()
    (run / "keep").write_bytes(b"original")
    monkeypatch.setattr(pipeline.uuid, "uuid4", lambda: ident)
    with pytest.raises(pipeline.RunFailed) as err:
        pipeline.run_pipeline(PipelineConfig(root))
    assert err.value.run is None
    assert list(run.iterdir()) == [run / "keep"]
    assert (run / "keep").read_bytes() == b"original"


def test_exclusive_file(root):
    evidence.write(root, "request.json", {"x": 1})
    with pytest.raises(FileExistsError):
        evidence.write(root, "request.json", {"x": 2})
    assert json.loads((root / "request.json").read_bytes()) == {"x": 1}


@pytest.mark.parametrize("target,stage,completed", [("make_request", "P02", ["P01"]), ("forecast", "P03", ["P01", "P02"]), ("verify", "P04", ["P01", "P02", "P03"])])
def test_fail_fast(root, monkeypatch, target, stage, completed):
    seen = []
    def fail(*args):
        seen.append(target)
        raise ValueError("sensitive test message")
    monkeypatch.setattr(pipeline, target, fail)
    def unexpected(*args):
        seen.append("downstream")
        raise AssertionError()
    if stage == "P02":
        monkeypatch.setattr(pipeline, "forecast", unexpected)
    if stage in ("P02", "P03"):
        monkeypatch.setattr(pipeline, "verify", unexpected)
    with pytest.raises(pipeline.RunFailed) as err:
        pipeline.run_pipeline(PipelineConfig(root))
    assert err.value.stage == stage and seen == [target]
    run = err.value.run
    assert {p.name for p in run.iterdir()} == {"failure.json"}
    record = json.loads((run / "failure.json").read_bytes())
    assert [s["stage"] for s in record["completed_stages"]] == completed
    assert record["status"] == "FAILED" and record["failed_stage"] == stage
    assert b"sensitive test message" not in (run / "failure.json").read_bytes()
    with pytest.raises(PipelineError):
        evidence.check_run(run)


def test_p05_failure(root, monkeypatch):
    real_write = evidence.write
    def fail(run, name, obj):
        if name == "forecast.json":
            raise OSError("injected")
        return real_write(run, name, obj)
    monkeypatch.setattr(evidence, "write", fail)
    with pytest.raises(pipeline.RunFailed) as err:
        pipeline.run_pipeline(PipelineConfig(root))
    assert err.value.stage == "P05"
    assert {p.name for p in err.value.run.iterdir()} == {"request.json", "failure.json"}
    with pytest.raises(PipelineError):
        evidence.check_run(err.value.run)


def test_finalization_failure(root, monkeypatch):
    real_write = evidence.write
    def fail(run, name, obj):
        if name == "manifest.json":
            (run / name).write_bytes(b'{"status":')
            raise OSError("injected")
        return real_write(run, name, obj)
    monkeypatch.setattr(evidence, "write", fail)
    with pytest.raises(pipeline.RunFailed) as err:
        pipeline.run_pipeline(PipelineConfig(root))
    assert err.value.stage == "P05"
    with pytest.raises(PipelineError):
        evidence.check_run(err.value.run)


@pytest.mark.parametrize("mutation", ["wrong_horizon", "wrong_target", "wrong_value", "negative", "nan", "bool", "missing", "reversed", "wrong_model", "wrong_mode", "wrong_cutoff", "extra_field"])
def test_oracle_rejects_bad_forecast(mutation):
    request = make_request()
    result = copy.deepcopy(forecast(request, SyntheticWeeklyNaive()))
    row = result["forecasts"][0]
    if mutation == "wrong_horizon": row["horizon"] = 2
    elif mutation == "wrong_target": row["target_period_utc"] = "2028-02-29T02:00:00Z"
    elif mutation == "wrong_value": row["predicted_mwh"] = 20001
    elif mutation == "negative": row["predicted_mwh"] = -10001
    elif mutation == "nan": row["predicted_mwh"] = float("nan")
    elif mutation == "bool": row["predicted_mwh"] = True
    elif mutation == "missing": result["forecasts"].pop()
    elif mutation == "reversed": result["forecasts"].reverse()
    elif mutation == "wrong_model": result["model_id"] = "genuine"
    elif mutation == "wrong_mode": result["execution_mode"] = "genuine"
    elif mutation == "wrong_cutoff": result["source_cutoff_utc"] = "2028-02-29T00:00:00Z"
    elif mutation == "extra_field": row["extra"] = 1
    with pytest.raises(PipelineError):
        verify(request, result)


def test_bad_input_rejected():
    request = make_request()
    result = forecast(request, SyntheticWeeklyNaive())
    request["observations"][0]["demand_mwh"] = 1
    with pytest.raises(PipelineError):
        verify(request, result)


@pytest.mark.parametrize("mutation", ["missing_manifest", "extra_file", "altered_bytes", "failed_status", "bad_stage", "bad_source", "rehash_wrong_value", "truncated_manifest"])
def test_evidence_rejects_incomplete_or_changed_run(root, mutation):
    run = pipeline.run_pipeline(PipelineConfig(root))
    path = run / "manifest.json"
    manifest = json.loads(path.read_bytes())
    if mutation == "missing_manifest": path.unlink()
    elif mutation == "extra_file": (run / "extra").write_bytes(b"x")
    elif mutation == "altered_bytes": (run / "forecast.json").write_bytes(b"{}\n")
    elif mutation == "truncated_manifest": path.write_bytes(b'{"status":')
    else:
        if mutation == "failed_status": manifest["status"] = "FAILED"
        elif mutation == "bad_stage": manifest["stages"][0]["stage"] = "P02"
        elif mutation == "bad_source": manifest["sources"][evidence.SOURCE_NAMES[0]] = "0" * 64
        elif mutation == "rehash_wrong_value":
            data = json.loads((run / "forecast.json").read_bytes())
            data["forecasts"][0]["predicted_mwh"] = 1
            raw = evidence.encoded(data)
            (run / "forecast.json").write_bytes(raw)
            manifest["artifacts"]["forecast.json"] = {"sha256": evidence.sha(raw), "bytes": len(raw)}
        path.write_bytes(evidence.encoded(manifest))
    with pytest.raises((PipelineError, OSError)):
        evidence.check_run(run)


def test_symlink_root(root):
    other = root.parent / "other"
    root.rename(other)
    try:
        root.symlink_to(other, target_is_directory=True)
    except OSError:
        pytest.skip("Symbolic link creation unavailable")
    with pytest.raises(pipeline.RunFailed):
        pipeline.run_pipeline(PipelineConfig(root))
    assert not list(other.iterdir())


def test_cli(root):
    source_root = Path(pipeline.__file__).parent.parent.absolute()
    bootstrap = "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('scripts.run_forecast_pipeline',run_name='__main__')"
    def cli(*args):
        return subprocess.run([sys.executable, "-I", "-B", "-c", bootstrap, str(source_root), *args],
                              cwd=root.parent, capture_output=True, text=True, timeout=30)
    ok = cli("run", "--output-root", str(root))
    assert ok.returncode == 0, ok.stderr
    run = root / ok.stdout.strip().split()[1]
    assert cli("verify", "--run-directory", str(run)).returncode == 0
    (run / "forecast.json").write_bytes(b"{}\n")
    assert cli("verify", "--run-directory", str(run)).returncode == 1
    assert cli("run", "--output-root", "relative").returncode == 1
    assert cli("run", "--output-root", str(root), "--model", "genuine").returncode == 2


def test_wrong_root_name(root):
    other = root.parent / "not-the-designated-root"
    other.mkdir()
    with pytest.raises(pipeline.RunFailed):
        pipeline.run_pipeline(PipelineConfig(other))
    assert not list(other.iterdir())


def test_git_worktree_root_rejected(root):
    (root.parent / ".git").mkdir()
    with pytest.raises(pipeline.RunFailed):
        pipeline.run_pipeline(PipelineConfig(root))
    assert not list(root.iterdir())


def test_source_change_blocks_finalization(root, monkeypatch):
    real = evidence.fingerprints
    calls = []
    def changed():
        result = real()
        calls.append(1)
        if len(calls) > 1:
            result[evidence.SOURCE_NAMES[0]] = "0" * 64
        return result
    monkeypatch.setattr(evidence, "fingerprints", changed)
    with pytest.raises(pipeline.RunFailed) as err:
        pipeline.run_pipeline(PipelineConfig(root))
    assert err.value.stage == "P05"
    assert not (err.value.run / "manifest.json").exists()
    assert (err.value.run / "failure.json").is_file()


def test_hardlinked_artifact_rejected(root):
    run = pipeline.run_pipeline(PipelineConfig(root))
    try:
        os.link(run / "forecast.json", root / "other-link")
    except OSError:
        pytest.skip("Hard link creation unavailable")
    with pytest.raises(PipelineError):
        evidence.check_run(run)


def test_invalid_artifact_name(root):
    with pytest.raises(PipelineError):
        evidence.write(root, "../outside.json", {})
    assert not (root.parent / "outside.json").exists()
