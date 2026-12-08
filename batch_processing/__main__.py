import argparse
import json
from pathlib import Path

from batch_processing.workflow import summarize_batch_file


def main() -> None:
    # Create an ArgumentParser
    parser = argparse.ArgumentParser(description="Process and summarize data from a CSV file.")

    # Add one positional argument named csv_path
    parser.add_argument("csv_path", type=Path, help="Path to the input CSV file")
    parser.add_argument("--output", type=Path, help="Optional JSON report destination")

    # Parse the arguments
    args = parser.parse_args()

    try:
        # Pass path into summarize_batch_file()
        summary = summarize_batch_file(args.csv_path)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))

    # Save the report only after input validation succeeds.
    if args.output is not None:
        try:
            with args.output.open("x", encoding="utf-8", newline="\n") as report:
                report.write(json.dumps(summary) + "\n")
        except FileExistsError:
            parser.error(f"output file already exists: {args.output}")
        except OSError as exc:
            parser.error(str(exc))

    # Print returned dictionary as JSON
    print(json.dumps(summary))


if __name__ == "__main__":
    main()