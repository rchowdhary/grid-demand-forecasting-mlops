"""Copy only the six batch modules and existing Dockerfile into an external context."""
import argparse
import json
from pathlib import Path
from prepare_forecast_context import copy_allowlist

BATCH_SOURCES = tuple("batch_processing/" + n + ".py" for n in (
    "__init__", "__main__", "batch_summary", "csv_io", "validation", "workflow"))


def prepare(repo, destination):
    return copy_allowlist(repo, destination, BATCH_SOURCES + ("Dockerfile",))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--context", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.repo, a.context), sort_keys=True, indent=2))
