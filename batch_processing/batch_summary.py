
def summarize_batch(records: list[dict[str, str]]) -> dict[str, int]:
    """Summarize successful and failed batch records."""

    # Validate the outer input.
    if not isinstance(records, list):
        raise TypeError("records must be type list")

    summary = {
        "total": 0,
        "success": 0,
        "failed": 0,
    }

    # Process and validate each record.
    for record in records:
        if not isinstance(record, dict):
            raise TypeError("all elements in records must be type dictionary")
        if "status" not in record:
            raise ValueError("all keys in elements must be 'status'")

        status = record["status"]
        if not isinstance(status, str):
            raise TypeError("all values must be type string")
        if status not in ["success", "failed"]:
            raise ValueError("all values must be either 'success' or 'failed'")

        # Update the counts.
        summary["total"] += 1
        summary[status] += 1

    return summary
