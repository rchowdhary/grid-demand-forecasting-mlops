"""Contracts for the offline, synthetic-only forecast pipeline."""
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re

ORIGIN = "2028-02-29T00:00:00Z"
MODE = "synthetic"
MODEL = "synthetic_weekly_naive_v1"
ROOT_NAME = "WP-04.5-synthetic-pipeline-runs-v1"
STAGES = ("P01", "P02", "P03", "P04", "P05")
RUN_PATTERN = re.compile(r"run-[0-9a-f]{32}")

class PipelineError(RuntimeError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code

@dataclass(frozen=True)
class PipelineConfig:
    output_root: Path
    origin_utc: str = ORIGIN
    execution_mode: str = MODE

    def validate(self):
        if type(self.origin_utc) is not str or self.origin_utc != ORIGIN:
            raise PipelineError("INVALID_ORIGIN")
        if type(self.execution_mode) is not str or self.execution_mode != MODE:
            raise PipelineError("INVALID_MODE")
        if not isinstance(self.output_root, Path) or not self.output_root.is_absolute():
            raise PipelineError("INVALID_OUTPUT_ROOT")
        if self.output_root.name != ROOT_NAME or ".." in self.output_root.parts:
            raise PipelineError("INVALID_OUTPUT_ROOT")

    def identity(self):
        return {"schema_version": "v1", "fixture_id": "synthetic_leap_day_v1",
                "origin_utc": self.origin_utc, "execution_mode": self.execution_mode,
                "model_id": MODEL}

def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
