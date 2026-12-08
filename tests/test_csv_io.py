from batch_processing.csv_io import load_batch_records


def test_load_batch_records(tmp_path):
    csv_path = tmp_path / "records.csv"

    csv_path.write_text(
        "status\nsuccess\nfailed\nsuccess\n",
        encoding="utf-8",
    )

    records = load_batch_records(csv_path)

    assert records == [
        {"status": "success"},
        {"status": "failed"},
        {"status": "success"},
    ]