"""Reviewed missing-label dispositions; strict quality is never reclassified.

Private cooperating writers only. No authenticated approvals, automatic recovery,
network activity, or power-loss durability guarantee. Public operations lock via
historical_acquisition; internal readers are called under that lock.
"""
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path

from .eia_source import json_bytes, map_record
from .validation import validate_hourly_window
from .provenance import canonical_bytes
from .snapshot_store import _root, _safe, _exists, _load as strict_load, _screen

VERSION = 'historical-disposition-v1'
REPORT_VERSION = 'historical-batch-report-v2'
CLASSIFICATION = 'reviewed_source_coverage_deficiency'
LEGACY_REPORT = '7245e353576d3c2e9502bfbc3d9cd7fab6c9c8d0771a14c127a30dd67a4fb6f4'
LEGACY_INVENTORY = '5a49dfeed6d572b00b152fad37e193d1fc3e2bca6f041de34cd0a9fed9eef93d'
LEGACY_SNAPSHOT = '82f15c3f-273e-467c-8de2-0334977a5140'
LEGACY_MANIFEST = '401ae3dfb21f818b33be49373cfcdca01d7217bc1f769a19b89e9d9828f561c2'


class DispositionError(ValueError):
    """Static failure code; retain evidence for review."""


def require(ok, code):
    if not ok:
        raise DispositionError(code)


def digest(raw):
    return sha256(raw).hexdigest()


def stamp(dt):
    return dt.isoformat().replace('+00:00', 'Z')


def report_path(root, index):
    require(type(index) is int and 1 <= index <= 216, 'disposition_report_index')
    return root.with_name(f'{root.name}-batch-{index:03d}.jsonl')


def read_bytes(path, limit=2**20):
    _safe(path, directory=False)
    require(path.stat().st_size <= limit, 'disposition_size_limit')
    return path.read_bytes()


def read_report(root, index):
    data = read_bytes(report_path(root, index))
    lines = data.decode('utf-8').splitlines()
    require(len(lines) == 2, 'disposition_report_incomplete')
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'disposition_report_duplicate_key')
            result[key] = value
        return result
    def refuse_constant(_):
        raise DispositionError('disposition_report_nonfinite')
    start, finish = (json.loads(line, object_pairs_hook=pairs,
                                 parse_constant=refuse_constant) for line in lines)
    require(type(start) is dict and type(finish) is dict and
            start.get('event') == 'start' and finish.get('event') == 'finish' and
            type(start.get('batch')) is int and start['batch'] == index and
            type(finish.get('batch')) is int and finish['batch'] == index,
            'disposition_report_event')
    return data, start, finish


def proposal(root, inv, wid, index):
    # Called only with a validated inventory, under the acquisition lock.
    from . import historical_acquisition as ac
    require(wid in ac.WINDOWS, 'disposition_unknown_window')
    entry = inv['windows'][wid]
    require(entry['state'] == entry['quality_status'] == 'rejected', 'disposition_not_rejected')
    window = ac.WINDOWS[wid]
    candidate = ac._verify(root, entry, window, inv['kind'])
    m = json.loads(candidate.manifest_json)
    raw = json.loads(candidate.raw_records_json)
    records = tuple(map_record(row) for row in raw)
    q = validate_hourly_window(records, start_utc=window.start_utc,
                               end_utc=window.end_exclusive_utc - timedelta(hours=1))
    # read_snapshot already independently reconstructs the full candidate.
    require(canonical_bytes(records) == candidate.canonical_records_json,
            'disposition_canonical_mismatch')
    counts = dict(expected_hours=q.expected_hours, received_records=q.returned_records,
                  unique_in_window_timestamps=q.unique_in_window_timestamps,
                  valid_hours=len(q.valid_hours), null_hours=len(q.null_hours),
                  missing_hours=len(q.missing_hours), duplicate_hours=len(q.duplicate_hours),
                  invalid_hours=len(q.invalid_hours),
                  issue_counts=dict(Counter(issue.code.value for issue in q.issues)))
    require(json_bytes(counts) == json_bytes(entry['quality_counts']) == json_bytes(m['quality_counts']),
            'disposition_counter_mismatch')
    require(q.missing_hours and q.valid_hours and not q.duplicate_hours and not q.invalid_hours and
            set(counts['issue_counts']) <= {'missing_timestamp', 'null_measurement'} and
            counts['issue_counts'].get('missing_timestamp') == len(q.missing_hours) and
            counts['issue_counts'].get('null_measurement', 0) == len(q.null_hours) and
            len(raw) == m['reported_total'] == m['received_count'] == q.returned_records ==
            q.unique_in_window_timestamps == len(q.valid_hours) + len(q.null_hours) and
            q.returned_records + len(q.missing_hours) == window.expected_hours,
            'disposition_ineligible_quality')
    data, start, finish = read_report(root, index)
    require(start.get('plan_sha256') == inv['plan_sha256'] and
            finish.get('status') == 'stop_for_review' and
            finish.get('post_execution_integrity') == 'PASS' and
            finish.get('coordinator_stop_code') == 'quality_rejected' and
            finish.get('failed_stage') == 'coordinator_live_batch' and
            finish.get('exception_type') == 'AcquisitionError', 'disposition_report_failure')
    ids = start.get('window_ids')
    require(type(ids) is list and 1 <= len(ids) <= ac.MAX_BATCH and wid in ids and
            len(set(ids)) == len(ids) and all(w in ac.WINDOWS for w in ids), 'disposition_report_scope')
    if start.get('report_version') == finish.get('report_version') == REPORT_VERSION:
        require(start.get('kind') == finish.get('kind') == inv['kind'] and
                finish.get('rejected_window') == wid and
                finish.get('completed_prefix') == ids[:ids.index(wid)] and
                finish.get('rejected_entry_sha256') == digest(json_bytes(entry)),
                'disposition_report_binding')
    else:
        require(inv['kind'] == 'live_http_retrieval' and index == 11 and wid == 'TRAIN-097' and
                digest(data) == LEGACY_REPORT and entry['snapshot_id'] == LEGACY_SNAPSHOT and
                entry['manifest_sha256'] == LEGACY_MANIFEST and
                finish.get('observed_inventory_sha256') == LEGACY_INVENTORY and
                finish.get('unresolved_windows') == {wid: 'rejected'}, 'disposition_legacy_binding')
    # Reconstruct the incident's physical inventory transitions from the preserved
    # plan and immutable entries. Later completed windows must not affect this check.
    order = [w.window_id for w in ac.PLAN]
    pos = order.index(ids[0])
    where = ids.index(wid)
    require(ids == order[pos:pos+len(ids)] and
            start.get('expected_hours') == sum(ac.WINDOWS[w].expected_hours for w in ids) and
            start.get('max_reserved_attempts') == len(ids)*ac.POLICY.attempts,
            'disposition_report_chronology')
    replay = ac._initial(inv['kind'])
    require(all(inv['windows'][w]['state'] in ('completed','rejected') for w in order[:pos]),
            'disposition_report_before_scope')
    for w in order[:pos]:
        replay['windows'][w] = inv['windows'][w]
    require(start.get('inventory_before_sha256') == digest(json_bytes(replay)),
            'disposition_report_before_hash')
    require(all(inv['windows'][w]['state'] == 'completed' for w in ids[:where]),
            'disposition_report_prefix')
    for w in ids[:where+1]:
        replay['windows'][w] = inv['windows'][w]
    require(finish.get('observed_inventory_sha256') == digest(json_bytes(replay)) and
            finish.get('observed_inventory_states') == dict(Counter(e['state'] for e in replay['windows'].values())),
            'disposition_report_after_hash')
    h = finish.get('observed_inventory_sha256')
    require(type(h) is str and len(h) == 64 and all(c in '0123456789abcdef' for c in h),
            'disposition_report_inventory')
    finished = datetime.fromisoformat(finish['finished_at_utc'])
    require(finished.tzinfo == timezone.utc, 'disposition_report_time')
    return {'version': VERSION, 'classification': CLASSIFICATION,
            'rationale': 'complete_retrieval_missing_expected_labels_no_other_structural_issues',
            'kind': inv['kind'], 'plan_sha256': inv['plan_sha256'], 'window_id': wid,
            'window': window.as_dict(), 'snapshot_id': entry['snapshot_id'],
            'manifest_sha256': entry['manifest_sha256'], 'raw_sha256': m['raw_sha256'],
            'canonical_sha256': m['canonical_sha256'], 'original_quality_status': 'rejected',
            'entry_sha256': digest(json_bytes(entry)), 'quality_counts': counts,
            'missing_labels_utc': [stamp(h) for h in q.missing_hours],
            'null_labels_utc': [stamp(h) for h in q.null_hours],
            'failed_batch': index, 'failed_report_sha256': digest(data),
            'failure_inventory_sha256': h, 'failed_at_utc': stamp(finished)}


def approval_token(p):
    return f"APPROVE DISPOSITION {p['window_id']} {digest(json_bytes(p)).upper()}"


def verify_record(root, inv, wid, data):
    document = strict_load(data)
    require(type(document) is dict and set(document) == {'proposal', 'approval_token', 'disposed_at_utc'},
            'disposition_document_schema')
    p = document['proposal']
    expected = proposal(root, inv, wid, p['failed_batch'])
    require(json_bytes(p) == json_bytes(expected) and document['approval_token'] == approval_token(expected),
            'disposition_binding')
    timestamp = datetime.fromisoformat(document['disposed_at_utc'])
    require(timestamp.tzinfo == timezone.utc and stamp(timestamp) == document['disposed_at_utc'] and
            timestamp >= datetime.fromisoformat(expected['failed_at_utc']), 'disposition_time')
    return digest(data)


def verified_dispositions(root, inv):
    """Return window -> disposition SHA, refusing orphan/conflicting/staged evidence."""
    require(not any(root.glob('.disposition-*')), 'abandoned_disposition_write')
    base = root / 'dispositions'
    result = {}
    if _exists(base):
        _safe(base, directory=True)
        for path in sorted(base.iterdir()):
            wid = path.stem
            require(path.name == wid + '.json' and wid in inv['windows'] and wid not in result,
                    'disposition_unexpected_path')
            result[wid] = verify_record(root, inv, wid, read_bytes(path))
    return result


def _prepare(root, inv, wid, index):
    from . import historical_acquisition as ac
    # No persisting-state recovery during disposition preparation/application.
    require(all(e['state'] in ('pending', 'completed', 'rejected') for e in inv['windows'].values()),
            'disposition_unresolved_other_state')
    existing = ac._reconcile(root, inv, review=True)
    unresolved = [w for w,e in inv['windows'].items() if e['state'] == 'rejected' and w not in existing]
    require(unresolved == [wid], 'disposition_unresolved_scope')
    p = proposal(root, inv, wid, index)
    require(digest(read_bytes(root / 'inventory.json')) == p['failure_inventory_sha256'],
            'disposition_failure_inventory_changed')
    order = [w.window_id for w in ac.PLAN]
    position = order.index(wid)
    require(all(inv['windows'][w]['state'] == 'completed' or w in existing for w in order[:position]) and
            all(inv['windows'][w]['state'] == 'pending' for w in order[position+1:]),
            'disposition_chronology')
    return p


def prepare(root, wid, index, *, kind='live_http_retrieval'):
    from . import historical_acquisition as ac
    root = _root(Path(root))
    with ac._locked(root):
        require(_exists(root / 'inventory.json'), 'disposition_inventory_missing')
        return _prepare(root, ac._load(root, kind), wid, index)


def persist(root, wid, index, *, authorization, kind='live_http_retrieval'):
    """Explicit exact proposal token; no overwrite or automatic recovery."""
    from . import historical_acquisition as ac
    root = _root(Path(root))
    with ac._locked(root):
        require(_exists(root / 'inventory.json'), 'disposition_inventory_missing')
        inv = ac._load(root, kind)
        p = _prepare(root, inv, wid, index)
        require(type(authorization) is str and authorization == approval_token(p), 'disposition_not_authorized')
        document = {'proposal': p, 'approval_token': authorization,
                    'disposed_at_utc': stamp(datetime.now(timezone.utc))}
        _screen(document)
        data = json_bytes(document)
        verify_record(root, inv, wid, data)
        base = root / 'dispositions'
        if not _exists(base):
            base.mkdir(mode=0o700)
        _safe(base, directory=True)
        final = base / (wid + '.json')
        require(not _exists(final), 'disposition_conflict')
        staging = root / ('.disposition-' + wid)
        with staging.open('xb') as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        require(read_bytes(staging) == data, 'disposition_staging_readback')
        verify_record(root, inv, wid, read_bytes(staging))
        require(not _exists(final), 'disposition_conflict')
        # Same-filesystem promotion under cooperating acquisition lock only.
        os.rename(staging, final)
        require(read_bytes(final) == data, 'disposition_final_readback')
        return verify_record(root, inv, wid, read_bytes(final))
