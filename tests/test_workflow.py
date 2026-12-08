from batch_processing.workflow import summarize_batch_file


def test_summarize_batch_file(tmp_path):
    csv_path = tmp_path / "records.csv"

    csv_path.write_text(
        "status\nsuccess\nfailed\nsuccess\n",
        encoding="utf-8",
    )

    result = summarize_batch_file(csv_path)

    assert result == {
        "total": 3,
        "success": 2,
        "failed": 1,
    }