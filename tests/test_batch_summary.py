import pytest
from batch_processing.batch_summary import summarize_batch


def test_summarize_batch_counts_records():
    records = [
        {"status": "success"},
        {"status": "failed"},
        {"status": "success"},
    ]

    result = summarize_batch(records)

    assert result == {
        "total": 3,
        "success": 2,
        "failed": 1,
    }


def test_summarize_batch_handles_empty_list():
    result = summarize_batch([])

    assert result == {
        "total": 0,
        "success": 0,
        "failed": 0,
    }



@pytest.mark.parametrize(
    "records, expected_exception",
    [
        ("not a list", TypeError),
        ([123], TypeError),
        ([{}], ValueError),
        ([{"status": 123}], TypeError),
        ([{"status": "unknown"}], ValueError),
    ],
)
def test_summarize_batch_rejects_invalid_inputs(
    records, expected_exception
):
    with pytest.raises(expected_exception):
        summarize_batch(records)


def test_summarize_batch_does_not_modify_input():
    records = [
        {"status": "success"},
        {"status": "failed"},
    ]

    original_records = [
        record.copy() for record in records
    ]

    summarize_batch(records)

    assert records == original_records
