"""In-memory synthetic and controlled HTTP provenance; no persistence or live I/O."""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import math
from uuid import UUID

from .contracts import IssueCode
from .eia_source import AdaptedWindow, ROUTE, json_bytes

SCHEMA_VERSION = 'eia-pjm-adapter-v1'
SERIALIZATION_VERSION = 'typed-canonical-json-v1'


def sha256_hex(content: bytes) -> str:
    return sha256(content).hexdigest()


def _utc_string(value: datetime) -> str:
    if not isinstance(value, datetime) or value.tzinfo != timezone.utc:
        raise ValueError('timestamp must use timezone.utc')
    return value.isoformat().replace('+00:00', 'Z')


def _typed(value: object) -> list:
    """Explicit types avoid collisions between invalid values and sentinels.

    Numeric ints stay exact. Float hex retains the exact binary64 value, with
    explicit nonfinite classifications. This is an integrity encoding, not the
    validator's runtime schema or a training dataset format.
    """
    if value is None:
        return ['null']
    if type(value) is bool:
        return ['bool', value]
    if type(value) is int:
        return ['int', str(value)]
    if type(value) is float:
        return ['float', value.hex() if math.isfinite(value) else
                ('nan' if math.isnan(value) else ('+inf' if value > 0 else '-inf'))]
    if type(value) is str:
        return ['str', value]
    if isinstance(value, datetime):
        return ['utc-datetime', _utc_string(value)]
    if type(value) is list:
        return ['list', [_typed(v) for v in value]]
    if type(value) is dict:
        return ['mapping', [[key, _typed(value[key])] for key in sorted(value)]]
    raise TypeError('unsupported canonical value type')


def canonical_bytes(records: tuple) -> bytes:
    """Deterministically sort encoded rows without dropping duplicates."""
    rows = sorted((_typed(row) for row in records), key=json_bytes)
    return json_bytes({'serialization_version': SERIALIZATION_VERSION, 'records': rows})


@dataclass(frozen=True)
class SnapshotCandidate:
    """Immutable byte artifacts, not a persisted or promoted snapshot."""
    raw_records_json: bytes
    canonical_records_json: bytes
    manifest_json: bytes


def build_snapshot_candidate(adapted: AdaptedWindow, *, extraction_id: str,
                             extracted_at_utc: datetime) -> SnapshotCandidate:
    """Construct synthetic candidate only; caller supplies identity and clock.

    Structural paging failures yield no AdaptedWindow; recording failed attempts
    and atomic durable writes belong to the later extraction integration.
    """
    if not isinstance(adapted, AdaptedWindow):
        raise TypeError('expected AdaptedWindow')
    try:
        if not isinstance(extraction_id, str) or str(UUID(extraction_id)) != extraction_id:
            raise ValueError
    except (ValueError, AttributeError, TypeError):
        raise ValueError('extraction_id must be a canonical UUID') from None
    timestamp = _utc_string(extracted_at_utc)
    raw = adapted.raw_records_json
    canonical = canonical_bytes(adapted.canonical_records)
    report = adapted.report
    quality_counts = {
        'expected_hours': report.expected_hours,
        'received_records': report.returned_records,
        'unique_in_window_timestamps': report.unique_in_window_timestamps,
        'valid_hours': len(report.valid_hours), 'null_hours': len(report.null_hours),
        'missing_hours': len(report.missing_hours), 'duplicate_hours': len(report.duplicate_hours),
        'invalid_hours': len(report.invalid_hours),
        'issue_counts': dict(Counter(issue.code.value for issue in report.issues)),
    }
    # Conservative synthetic candidate policy: NULL alone is not structural
    # rejection. Missing/invalid/duplicate/out-of-window records prevent acceptance.
    rejected = any(issue.code != IssueCode.NULL_MEASUREMENT for issue in report.issues)
    manifest = {
        'extraction_id': extraction_id, 'source': 'EIA/EIA-930', 'route': ROUTE,
        'evidence_kind': 'synthetic_supplied_response',
        'request_parameters': adapted.window.request_parameters(),
        'window_start_utc': _utc_string(adapted.window.start_utc),
        'window_end_exclusive_utc': _utc_string(adapted.window.end_exclusive_utc),
        'extracted_at_utc': timestamp, 'api_version': adapted.api_version,
        'schema_version': SCHEMA_VERSION, 'serialization_version': SERIALIZATION_VERSION,
        'reported_total': adapted.reported_total, 'received_count': report.returned_records,
        'pages': [{'offset': o, 'length': l, 'received': n} for o, l, n in adapted.page_ranges],
        'quality_counts': quality_counts,
        'quality_policy': 'synthetic-strict-structure-null-preserved-v1',
        'raw_sha256': sha256_hex(raw), 'canonical_sha256': sha256_hex(canonical),
        'raw_encoding': 'decoded-record-array-json-v1-not-http-wire-bytes',
        'extraction_status': 'complete', 'quality_status': 'rejected' if rejected else 'candidate',
        'point_in_time_availability_established': False,
        'source_transactional_consistency_established': False,
    }
    return SnapshotCandidate(raw, canonical, json_bytes(manifest))


HTTP_MANIFEST_VERSION = 'eia-pjm-http-provenance-v2'


def _build_http_candidate(adapted, *, extraction_id, extracted_at_utc, receipt):
    """Internal construction/reconstruction; receipts are not authenticated.

    Public extraction entrypoints determine their evidence kind by execution
    path. Stored receipt reconstruction does not establish network events.
    """
    import json
    from .eia_http import (ENDPOINT, MAX_PAGES, MAX_RECORDS, MAX_PAGE_BYTES,
                          MAX_TOTAL_BYTES, MAX_ATTEMPTS)

    def require(condition):
        if not condition:
            raise ValueError('invalid HTTP receipt')

    def integer(value, minimum, maximum):
        return type(value) is int and minimum <= value <= maximum

    require(type(receipt) is dict and set(receipt) == {
        'kind', 'endpoint', 'started_at_utc', 'completed_at_utc', 'pages', 'decoded_bytes_read'})
    require(receipt['kind'] in ('mocked_http_response', 'live_http_retrieval'))
    require(receipt['endpoint'] == ENDPOINT)
    start = datetime.fromisoformat(receipt['started_at_utc'])
    end = datetime.fromisoformat(receipt['completed_at_utc'])
    require(_utc_string(start) == receipt['started_at_utc'] and _utc_string(end) == receipt['completed_at_utc'])
    require(start <= end and end == extracted_at_utc)
    require(type(receipt['pages']) is list and 1 <= len(receipt['pages']) == len(adapted.page_ranges) <= MAX_PAGES)
    require(integer(adapted.reported_total, 0, MAX_RECORDS))
    require(integer(receipt['decoded_bytes_read'], 1, MAX_TOTAL_BYTES))
    raw = json.loads(adapted.raw_records_json)
    successful_bytes = 0
    for page, (offset, length, received) in zip(receipt['pages'], adapted.page_ranges):
        require(type(page) is dict and set(page) == {'offset', 'length', 'received', 'reported_total', 'status', 'attempts', 'decoded_bytes', 'records_sha256'})
        require(integer(page['offset'], 0, MAX_RECORDS) and page['offset'] == offset)
        require(integer(page['length'], 1, 1000) and page['length'] == length)
        require(integer(page['received'], 0, length) and page['received'] == received)
        require(integer(page['reported_total'], 0, MAX_RECORDS) and page['reported_total'] == adapted.reported_total)
        require(type(page['status']) is int and page['status'] == 200)
        require(integer(page['attempts'], 1, MAX_ATTEMPTS))
        require(integer(page['decoded_bytes'], 1, MAX_PAGE_BYTES))
        require(page['records_sha256'] == sha256_hex(json_bytes(raw[offset:offset + received])))
        successful_bytes += page['decoded_bytes']
    require(successful_bytes <= receipt['decoded_bytes_read'])
    legacy = build_snapshot_candidate(adapted, extraction_id=extraction_id, extracted_at_utc=extracted_at_utc)
    manifest = json.loads(legacy.manifest_json)
    manifest.update(manifest_format=HTTP_MANIFEST_VERSION, evidence_kind=receipt['kind'],
                    quality_policy='strict-structure-null-preserved-v1', retrieval_receipt=receipt)
    return SnapshotCandidate(legacy.raw_records_json, legacy.canonical_records_json, json_bytes(manifest))
