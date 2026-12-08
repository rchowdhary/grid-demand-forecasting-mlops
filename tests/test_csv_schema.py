import pytest

from batch_processing.csv_io import load_batch_records


@pytest.mark.parametrize(
    "csv_text",
    [
        "",
        "id,name\n",
        "status,status\nsuccess,failed\n",
    ],
    ids=[
        "completely-empty",
        "missing-status-header",
        "duplicate-status-header",
    ],
)
def test_rejects_invalid_status_header(tmp_path, csv_text):
    csv_path = tmp_path / "records.csv"
    csv_path.write_text(csv_text, encoding="utf-8")

    with pytest.raises(ValueError, match="status"):
        load_batch_records(csv_path)


def test_accepts_valid_header_with_zero_records(tmp_path):
    csv_path = tmp_path / "records.csv"
    csv_path.write_text("status\n", encoding="utf-8")

    assert load_batch_records(csv_path) == []


def test_accepts_additional_csv_columns(tmp_path):
    csv_path = tmp_path / "records.csv"
    csv_path.write_text(
        "id,status\n1,success\n",
        encoding="utf-8",
    )

    assert load_batch_records(csv_path) == [
        {"id": "1", "status": "success"}
    ]
