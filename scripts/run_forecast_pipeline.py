"""Run with python -m scripts.run_forecast_pipeline from the source root."""
import argparse
from pathlib import Path
import sys
from grid_demand.pipeline_contract import PipelineConfig
from grid_demand.pipeline import run_pipeline, RunFailed
from grid_demand.pipeline_evidence import check_run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline synthetic forecasting only")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--output-root", type=Path, required=True)
    audit = commands.add_parser("verify")
    audit.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        try:
            path = run_pipeline(PipelineConfig(args.output_root))
        except RunFailed as exc:
            print(f"FAILED {exc.stage} {exc.code}" + (f" {exc.run.name}" if exc.run else ""), file=sys.stderr)
            return 1
        print(f"SUCCEEDED {path.name}")
    else:
        try:
            check_run(args.run_directory)
        except Exception:
            print("FAILED EVIDENCE_REJECTED", file=sys.stderr)
            return 1
        print(f"VERIFIED {args.run_directory.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
