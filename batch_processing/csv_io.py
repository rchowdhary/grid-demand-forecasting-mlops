import csv
from pathlib import Path

def load_batch_records(path: Path) -> list[dict[str, str]]:
    """Load batch records from a CSV file."""
    # Open the CSV file using UTF-8 encoding
    with path.open(mode="r", encoding="utf-8", newline="") as file:
        # Read CSV header and rows
        reader = csv.DictReader(file)
        # Validate the CSV header before reading data rows.
        fieldnames = reader.fieldnames
        if fieldnames is None or fieldnames.count("status") != 1:
            raise ValueError("CSV must contain exactly one status column")

        # Return records as list of dictionaries
        records = list(reader)

    return records