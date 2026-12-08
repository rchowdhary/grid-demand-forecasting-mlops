import csv
import json
import subprocess
import sys


def test_cli_summarizes_csv(tmp_path):
    csv_file = tmp_path / "records.csv"

    rows = [
        ["id", "status"],
        [1, "success"],
        [2, "success"],
        [3, "failed"],
    ]

    with open(csv_file, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    result = subprocess.run(
        [sys.executable, "-m", "batch_processing", str(csv_file)],
        capture_output=True,
        text=True,
        check=True,
    )

    output_data = json.loads(result.stdout)

    assert output_data["total"] == 3
    assert output_data["success"] == 2
    assert output_data["failed"] == 1



def test_cli_missing_file(tmp_path):
    nonexistent_csv_file = tmp_path / "missing.csv"

    result = subprocess.run(
        [sys.executable, "-m", "batch_processing", str(nonexistent_csv_file)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "missing.csv" in result.stderr
    assert "Traceback" not in result.stderr