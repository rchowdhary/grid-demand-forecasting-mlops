"""Pure EIA-930 response adapter. No HTTP, file I/O, or credential handling."""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import re
from math import isfinite
from typing import Any

from .contracts import QualityReport
from .validation import validate_hourly_window

ROUTE = '/v2/electricity/rto/region-data/data'
HOUR = timedelta(hours=1)
MAX_PAGES = 200
MAX_ROWS = 5000
_PERIOD = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}')
_NUMBER = re.compile(r'[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?')
_INTEGER = re.compile(r'[+-]?[0-9]+')


class SourceResponseError(ValueError):
    """Unsafe or incomplete supplied response; messages omit source contents."""


def utc_hour(value: object) -> bool:
    return (isinstance(value, datetime) and value.tzinfo == timezone.utc
            and value.minute == value.second == value.microsecond == 0)


@dataclass(frozen=True)
class ExtractionWindow:
    """Half-open selection of hour-ending labels, not physical intervals."""
    start_utc: datetime
    end_exclusive_utc: datetime

    def __post_init__(self) -> None:
        if not utc_hour(self.start_utc) or not utc_hour(self.end_exclusive_utc):
            raise ValueError('window requires canonical UTC hours')
        if not HOUR <= self.end_exclusive_utc - self.start_utc <= timedelta(days=7):
            raise ValueError('window must contain 1 to 168 hourly labels')

    @property
    def end_inclusive_utc(self) -> datetime:
        return self.end_exclusive_utc - HOUR

    def request_parameters(self) -> dict[str, Any]:
        """Allowlisted query description; no API key, URL, or request echo."""
        return {'frequency': 'hourly', 'data': ['value'],
                'facets': {'respondent': ['PJM'], 'type': ['D']},
                'start': self.start_utc.isoformat()[:13],
                'end': self.end_inclusive_utc.isoformat()[:13],
                'sort': [{'column': 'period', 'direction': 'asc'}]}


@dataclass(frozen=True)
class SuppliedPage:
    """Caller supplies the requested offset/length and decoded JSON envelope."""
    offset: int
    length: int
    payload: object


@dataclass(frozen=True)
class AdaptedWindow:
    window: ExtractionWindow
    reported_total: int
    page_ranges: tuple[tuple[int, int, int], ...]
    raw_records_json: bytes
    api_version: str | None
    report: QualityReport

    @property
    def canonical_records(self) -> tuple[Any, ...]:
        """Fresh detached mappings; callers cannot mutate the stored evidence."""
        return tuple(map_record(row) for row in json.loads(self.raw_records_json))


def _json_tree(value: object) -> bool:
    if value is None or type(value) in (bool, int, str):
        return True
    if type(value) is float:
        return isfinite(value)
    if type(value) is list:
        return all(_json_tree(v) for v in value)
    if type(value) is dict:
        return all(type(k) is str and _json_tree(v) for k, v in value.items())
    return False


def json_bytes(value: object) -> bytes:
    """Versioned project JSON encoding (not RFC 8785 or HTTP wire bytes)."""
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(',', ':')).encode('ascii')


def _count(value: object) -> int:
    if type(value) is str and re.fullmatch(r'[0-9]{1,10}', value):
        value = int(value)
    if type(value) is not int or not 0 <= value <= MAX_ROWS:
        raise SourceResponseError('invalid or excessive reported total')
    return value


def _period(value: object) -> object:
    if isinstance(value, str) and _PERIOD.fullmatch(value):
        try:
            return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return value  # Existing validator diagnoses malformed timestamps.


def _measurement(value: object) -> object:
    if not isinstance(value, str):
        return value
    if value.lower() in ('nan', '+nan', '-nan', 'inf', '+inf', '-inf',
                         'infinity', '+infinity', '-infinity'):
        return float(value)
    if _NUMBER.fullmatch(value):
        try:
            return int(value) if _INTEGER.fullmatch(value) else float(value)
        except (ValueError, OverflowError):
            pass
    return value  # Do not turn malformed values into NULL.


def map_record(record: object) -> Any:
    """Keep every row in source order, including diagnostically invalid rows."""
    if not isinstance(record, dict):
        return record
    result = {}
    for source, target in (('period', 'period_utc'), ('respondent', 'respondent'),
                           ('type', 'measurement_type'), ('value-units', 'units'),
                           ('value', 'demand_mwh')):
        if source in record:
            value = record[source]
            result[target] = (_period(value) if source == 'period' else
                              _measurement(value) if source == 'value' else value)
    return result


def adapt_pages(window: ExtractionWindow, pages: tuple[SuppliedPage, ...]) -> AdaptedWindow:
    """Validate complete supplied pagination, then use the existing validator.

    Page metadata is caller-supplied; this cannot establish actual HTTP success
    or transactional source consistency. No partial result is returned on error.
    """
    if not isinstance(window, ExtractionWindow):
        raise TypeError('expected ExtractionWindow')
    if not isinstance(pages, (tuple, list)) or not 1 <= len(pages) <= MAX_PAGES:
        raise SourceResponseError('invalid page count')
    rows: list[Any] = []
    ranges = []
    total = None
    version = None
    for page in pages:
        if (not isinstance(page, SuppliedPage) or type(page.offset) is not int
                or page.offset != len(rows) or type(page.length) is not int
                or not 1 <= page.length <= MAX_ROWS):
            raise SourceResponseError('invalid page offset or length')
        if total is not None and len(rows) == total:
            raise SourceResponseError('unexpected page after completion')
        body = page.payload
        if not isinstance(body, dict) or 'error' in body or 'errors' in body:
            raise SourceResponseError('invalid or error response envelope')
        reported_version = body.get('apiVersion')
        if reported_version is not None:
            if not isinstance(reported_version, str) or not re.fullmatch(r'[0-9]{1,3}(?:\.[0-9]{1,3}){0,3}', reported_version):
                raise SourceResponseError('invalid source API version')
            if version is not None and reported_version != version:
                raise SourceResponseError('API version changed across pages')
            version = reported_version
        response = body.get('response')
        if not isinstance(response, dict) or 'error' in response or 'errors' in response:
            raise SourceResponseError('invalid response object')
        current = _count(response.get('total'))
        if total is None:
            total = current
        if current != total:
            raise SourceResponseError('reported total changed across pages')
        data = response.get('data')
        if not isinstance(data, list) or len(data) != min(page.length, total - len(rows)):
            raise SourceResponseError('incomplete or excessive page data')
        if not _json_tree(data):
            raise SourceResponseError('source records must be decoded finite JSON')
        ranges.append((page.offset, page.length, len(data)))
        rows.extend(data)
    if total is None or len(rows) != total:
        raise SourceResponseError('pagination did not reach reported total')
    # Serialize and detach from caller-owned mutable dictionaries before mapping.
    raw = json_bytes(rows)
    canonical = tuple(map_record(row) for row in json.loads(raw))
    periods = [r.get('period_utc') for r in canonical if isinstance(r, dict)]
    valid_periods = [p for p in periods if utc_hour(p)]
    if any(a > b for a, b in zip(valid_periods, valid_periods[1:])):
        raise SourceResponseError('valid period labels are not in requested ascending order')
    report = validate_hourly_window(canonical, start_utc=window.start_utc,
                                    end_utc=window.end_inclusive_utc)
    return AdaptedWindow(window, total, tuple(ranges), raw, version, report)
