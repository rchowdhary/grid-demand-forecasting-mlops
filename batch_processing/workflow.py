from pathlib import Path
from batch_processing.csv_io import load_batch_records
from batch_processing.batch_summary import summarize_batch


def summarize_batch_file(path: Path) -> dict[str, int]:
    """Load a batch CSV file and return its summary."""
    # Obtain the records
    records = load_batch_records(path)

    # Pass records into summarization function
    summary = summarize_batch(records)

    # Return summary
    return summary