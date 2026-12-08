"""Canonical UTC-hour data-quality reporting contracts (no EIA I/O)."""

from dataclasses import dataclass
from datetime import datetime
from enum import Enum


class IssueCode(str, Enum):
    INVALID_RECORD = "invalid_record"
    INVALID_TIMESTAMP = "invalid_timestamp"
    OUT_OF_WINDOW = "out_of_window"
    MISSING_TIMESTAMP = "missing_timestamp"
    DUPLICATE_IDENTICAL = "duplicate_identical"
    DUPLICATE_CONFLICTING = "duplicate_conflicting"
    METADATA_MISMATCH = "metadata_mismatch"
    MISSING_MEASUREMENT_FIELD = "missing_measurement_field"
    NULL_MEASUREMENT = "null_measurement"
    NONNUMERIC_MEASUREMENT = "nonnumeric_measurement"
    NONFINITE_MEASUREMENT = "nonfinite_measurement"
    NONPOSITIVE_MEASUREMENT = "nonpositive_measurement"


@dataclass(frozen=True)
class ValidationIssue:
    code: IssueCode
    row_number: int | None
    period_utc: datetime | None
    detail: str


@dataclass(frozen=True)
class HourInterval:
    start_utc: datetime
    end_utc: datetime
    hour_count: int


@dataclass(frozen=True)
class QualityReport:
    expected_hours: int
    returned_records: int
    unique_in_window_timestamps: int
    valid_hours: tuple[datetime, ...]
    null_hours: tuple[datetime, ...]
    missing_hours: tuple[datetime, ...]
    duplicate_hours: tuple[datetime, ...]
    invalid_hours: tuple[datetime, ...]
    null_intervals: tuple[HourInterval, ...]
    missing_intervals: tuple[HourInterval, ...]
    issues: tuple[ValidationIssue, ...]

    @property
    def valid_measurement_coverage(self) -> float:
        """Fraction of expected hours with one validated numeric measurement."""
        return len(self.valid_hours) / self.expected_hours
