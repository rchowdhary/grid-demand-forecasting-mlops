import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "csv_text",
    [
        "id,status\n1\n",
        "status\npending\n",
    ],
    ids=[
        "missing-value",
        "unsupported-status",
    ],
)
def test_cli_reports_invalid_rows_without_traceback(
    tmp_path, csv_text
):
    csv_path = tmp_path / "invalid_records.csv"
    csv_path.write_text(csv_text, encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "batch_processing",
            str(csv_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert "error:" in result.stderr
