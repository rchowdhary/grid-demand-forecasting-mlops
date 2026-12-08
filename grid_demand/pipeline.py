"""Sequential synthetic-only execution, with no retry/resume path."""
import sys
import time
import uuid
from .pipeline_contract import PipelineConfig, PipelineError, timestamp
from .pipeline_fixture import make_request
from .pipeline_verification import verify
from . import pipeline_evidence as evidence
from .serving_predictor import SyntheticWeeklyNaive, forecast


class RunFailed(PipelineError):
    def __init__(self, stage, run):
        super().__init__("PIPELINE_STAGE_FAILED")
        self.stage = stage
        self.run = run


def run_pipeline(config: PipelineConfig):
    run = None
    stages = []
    stage = "P01"
    started = timestamp()
    tick = time.monotonic_ns()
    def complete():
        stages.append({"stage": stage, "status": "SUCCEEDED", "started_utc": started,
                       "ended_utc": timestamp(), "duration_ns": time.monotonic_ns() - tick})
    def begin(next_stage):
        nonlocal stage, started, tick
        stage = next_stage
        started = timestamp()
        tick = time.monotonic_ns()
    try:
        if type(config) is not PipelineConfig:
            raise PipelineError("INVALID_CONFIGURATION")
        config.validate()
        evidence.validate_root(config.output_root)
        source_hashes = evidence.fingerprints()
        destination = config.output_root / ("run-" + uuid.uuid4().hex)
        destination.mkdir(exist_ok=False)
        run = destination
        complete()
        begin("P02")
        request = make_request()
        complete()
        begin("P03")
        result = forecast(request, SyntheticWeeklyNaive())
        complete()
        begin("P04")
        verification = verify(request, result)
        complete()
        begin("P05")
        records = {name: evidence.write(run, name, value) for name, value in
                   zip(evidence.ARTIFACTS, (request, result, verification), strict=True)}
        evidence.inspect_artifacts(run, records)
        if evidence.fingerprints() != source_hashes:
            raise PipelineError("SOURCE_CHANGED")
        if {p.name for p in run.iterdir()} != set(evidence.ARTIFACTS):
            raise PipelineError("INVALID_RUN_INVENTORY")
        # P05 records time through verification; manifest write is the final commit.
        complete()
        manifest = {"schema_version": "v1", "status": "SUCCEEDED", "run_id": run.name,
                    "configuration": config.identity(), "python_version": sys.version.split()[0],
                    "sources": source_hashes, "artifacts": records, "stages": stages}
        evidence.write(run, "manifest.json", manifest)
        return run
    except Exception:
        if run is not None:
            try:
                evidence.write(run, "failure.json", {"schema_version": "v1", "status": "FAILED",
                    "run_id": run.name, "failed_stage": stage, "code": "PIPELINE_STAGE_FAILED",
                    "completed_stages": [s for s in stages if s["stage"] != stage],
                    "failed_utc": timestamp()})
            except Exception:
                # A disk failure can prevent diagnostics. Never claim success.
                pass
        raise RunFailed(stage, run) from None
