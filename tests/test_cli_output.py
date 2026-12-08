import json
import subprocess
import sys


def run_cli(csv_path, output_path):
    return subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "batch_processing",
            str(csv_path),
            "--output",
            str(output_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_writes_json_report_and_preserves_stdout(tmp_path):
    csv_path = tmp_path / "records.csv"
    output_path = tmp_path / "summary.json"

    csv_path.write_text(
        "id,status\n1,success\n2,failed\n3,success\n",
        encoding="utf-8",
    )

    result = run_cli(csv_path, output_path)

    assert result.returncode == 0, result.stderr
    assert output_path.is_file()

    expected = {
        "total": 3,
        "success": 2,
        "failed": 1,
    }

    assert json.loads(result.stdout) == expected
    assert json.loads(
        output_path.read_text(encoding="utf-8")
    ) == expected


def test_cli_refuses_to_overwrite_existing_report(tmp_path):
    csv_path = tmp_path / "records.csv"
    output_path = tmp_path / "summary.json"

    csv_path.write_text(
        "status\nsuccess\n",
        encoding="utf-8",
    )

    original = b'{"protected": true}\n'
    output_path.write_bytes(original)

    result = run_cli(csv_path, output_path)

    assert result.returncode != 0
    assert "already exists" in result.stderr.lower(), result.stderr
    assert "Traceback" not in result.stderr
    assert result.stdout == ""
    assert output_path.read_bytes() == original


def test_cli_invalid_input_creates_no_report(tmp_path):
    csv_path = tmp_path / "invalid.csv"
    output_path = tmp_path / "summary.json"

    csv_path.write_text(
        "status\npending\n",
        encoding="utf-8",
    )

    result = run_cli(csv_path, output_path)

    assert result.returncode != 0
    assert "all values must be either" in result.stderr
    assert "Traceback" not in result.stderr
    assert not output_path.exists()
