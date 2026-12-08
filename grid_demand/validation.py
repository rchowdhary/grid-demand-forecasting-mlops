"""Strict, nonmutating synthetic-hourly-window validator.

Input timestamps must already be canonical, UTC-aware, hour-aligned datetimes.
No raw EIA timestamp parsing, retrieval, persistence, or forecasting occurs here.
The window is inclusive at both endpoints and represents hourly ending times.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from math import isfinite

from .contracts import HourInterval, IssueCode, QualityReport, ValidationIssue

_HOUR = timedelta(hours=1)
_EXPECTED_METADATA = {
    "respondent": "PJM",
    "measurement_type": "D",
    "units": "megawatthours",
}


def _is_utc_hour(value: object) -> bool:
    return (
        isinstance(value, datetime)
        and value.tzinfo == timezone.utc
        and value.minute == 0
        and value.second == 0
        and value.microsecond == 0
    )


def _intervals(hours: list[datetime]) -> tuple[HourInterval, ...]:
    if not hours:
        return ()
    ordered = sorted(hours)
    start = previous = ordered[0]
    result = []
    for hour in ordered[1:]:
        if hour - previous != _HOUR:
            result.append(HourInterval(start, previous, int((previous - start) / _HOUR) + 1))
            start = hour
        previous = hour
    result.append(HourInterval(start, previous, int((previous - start) / _HOUR) + 1))
    return tuple(result)


def validate_hourly_window(
    records: Sequence[Mapping[str, object]],
    *,
    start_utc: datetime,
    end_utc: datetime,
) -> QualityReport:
    """Classify every expected UTC hour without inventing or altering demand.

    Duplicate hours are excluded from valid and NULL hour sets, including when
    repeated source records agree. Only single-record, valid-metadata hours may
    contribute either a valid numerical measurement or a NULL measurement.
    """
    if not _is_utc_hour(start_utc) or not _is_utc_hour(end_utc):
        raise ValueError("window boundaries must be UTC-aware, hour-aligned datetimes")
    if end_utc < start_utc:
        raise ValueError("end_utc precedes start_utc")
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")

    expected_count = int((end_utc - start_utc) / _HOUR) + 1
    expected = [start_utc + index * _HOUR for index in range(expected_count)]
    grouped: dict[datetime, list[tuple[int, Mapping[str, object]]]] = defaultdict(list)
    issues: list[ValidationIssue] = []

    def issue(
        code: IssueCode,
        row_number: int | None,
        period_utc: datetime | None,
        detail: str,
    ) -> None:
        issues.append(ValidationIssue(code, row_number, period_utc, detail))

    for row_number, record in enumerate(records, start=1):
        if not isinstance(record, Mapping):
            issue(IssueCode.INVALID_RECORD, row_number, None, "record is not a mapping")
            continue
        period = record.get("period_utc")
        if not _is_utc_hour(period):
            issue(IssueCode.INVALID_TIMESTAMP, row_number, None, "period_utc is not canonical UTC hour")
            continue
        if period < start_utc or period > end_utc:
            issue(IssueCode.OUT_OF_WINDOW, row_number, period, "outside requested inclusive window")
            continue
        grouped[period].append((row_number, record))

    valid_hours: list[datetime] = []
    null_hours: list[datetime] = []
    missing_hours: list[datetime] = []
    duplicate_hours: list[datetime] = []
    invalid_hours: list[datetime] = []

    for hour in expected:
        entries = grouped.get(hour, [])
        if not entries:
            missing_hours.append(hour)
            issue(IssueCode.MISSING_TIMESTAMP, None, hour, "no record for expected hour")
            continue
        if len(entries) > 1:
            duplicate_hours.append(hour)
            records_equal = all(dict(row) == dict(entries[0][1]) for _, row in entries[1:])
            code = IssueCode.DUPLICATE_IDENTICAL if records_equal else IssueCode.DUPLICATE_CONFLICTING
            issue(code, entries[0][0], hour, f"{len(entries)} records for this hour")
            continue

        row_number, record = entries[0]
        mismatches = [
            name for name, expected_value in _EXPECTED_METADATA.items()
            if record.get(name) != expected_value
        ]
        if mismatches:
            invalid_hours.append(hour)
            issue(IssueCode.METADATA_MISMATCH, row_number, hour, "fields: " + ", ".join(mismatches))
            continue
        if "demand_mwh" not in record:
            invalid_hours.append(hour)
            issue(IssueCode.MISSING_MEASUREMENT_FIELD, row_number, hour, "demand_mwh field absent")
            continue

        value = record["demand_mwh"]
        if value is None:
            null_hours.append(hour)
            issue(IssueCode.NULL_MEASUREMENT, row_number, hour, "source value is NULL")
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            invalid_hours.append(hour)
            issue(IssueCode.NONNUMERIC_MEASUREMENT, row_number, hour, "expected int or float")
        else:
            # Python integers are finite even when too large to cast to float.
            finite = True if isinstance(value, int) else isfinite(value)
            if not finite:
                invalid_hours.append(hour)
                issue(IssueCode.NONFINITE_MEASUREMENT, row_number, hour, "non-finite numeric value")
            elif value <= 0:
                invalid_hours.append(hour)
                issue(IssueCode.NONPOSITIVE_MEASUREMENT, row_number, hour, "demand must be positive")
            else:
                valid_hours.append(hour)

    return QualityReport(
        expected_hours=expected_count,
        returned_records=len(records),
        unique_in_window_timestamps=len(grouped),
        valid_hours=tuple(valid_hours),
        null_hours=tuple(null_hours),
        missing_hours=tuple(missing_hours),
        duplicate_hours=tuple(duplicate_hours),
        invalid_hours=tuple(invalid_hours),
        null_intervals=_intervals(null_hours),
        missing_intervals=_intervals(missing_hours),
        issues=tuple(issues),
    )
