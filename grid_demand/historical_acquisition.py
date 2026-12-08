"""Bounded sequential acquisition; cooperating private filesystem only.

Inventory replacements are atomic on the same filesystem, not power-loss safe.
Uncertain attempts never automatically retry. Mock and live stores are separate.
"""
import asyncio
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import time
from uuid import UUID

import httpx

from .historical_plan import build_plan, plan_sha256
from .eia_source import ExtractionWindow, json_bytes
from .eia_http import HttpPolicy, ExtractionError, ENDPOINT
from .extraction import extract_live, extract_mocked
from .snapshot_store import (persist_snapshot, read_snapshot, SnapshotError,
                             _root, _safe, _exists)
from .provenance import HTTP_MANIFEST_VERSION

POLICY = HttpPolicy(page_size=256, page_limit=1, record_limit=256,
                    page_bytes=2097152, total_bytes=2097152, attempts=4,
                    deadline=120, connect_timeout=5, read_timeout=30, interval=1)
MAX_BATCH = 10
BATCH_SECONDS = 1500
PAUSE = 2
VERSION = 'historical-inventory-v1'
PLAN = build_plan()
WINDOWS = {w.window_id: w for w in PLAN}


class AcquisitionError(ValueError):
    """Sanitized stop condition; retain evidence for review."""


def _require(ok, code):
    if not ok:
        raise AcquisitionError(code)


def _uuid(value):
    try:
        return type(value) is str and str(UUID(value)) == value
    except ValueError:
        return False


def _initial(kind):
    return {'version': VERSION, 'plan_sha256': plan_sha256(PLAN), 'kind': kind,
            'policy': dict(vars(POLICY)), 'windows': {w.window_id: {
                'state': 'pending', 'reserved_attempts': 0, 'snapshot_id': None,
                'manifest_sha256': None, 'quality_status': None,
                'quality_counts': None, 'failure': None} for w in PLAN}}


def _load(root, kind):
    path = root / 'inventory.json'
    if not _exists(path):
        # Never initialize over orphaned snapshots or abandoned staging data.
        _require(not any(_exists(root / name) for name in ('snapshots', '.staging', 'dispositions')),
                 'inventory_missing_with_storage')
        return _initial(kind)
    _safe(path, directory=False)
    raw = path.read_bytes()
    try:
        inv = json.loads(raw)
        template = _initial(kind)
        _require(json_bytes(inv) == raw and set(inv) == set(template), 'inventory_format')
        _require(all(inv[k] == template[k] for k in template if k != 'windows'), 'inventory_scope')
        _require(set(inv['windows']) == set(WINDOWS), 'inventory_windows')
        known = set()
        for entry in inv['windows'].values():
            _require(set(entry) == set(template['windows'][PLAN[0].window_id]), 'inventory_entry')
            state = entry['state']
            _require(state in ('pending', 'running', 'persisting', 'completed', 'rejected', 'failed'), 'inventory_state')
            _require(type(entry['reserved_attempts']) is int and entry['reserved_attempts'] == (0 if state == 'pending' else POLICY.attempts), 'inventory_budget')
            identity = entry['snapshot_id']
            has_snapshot = state in ('persisting', 'completed', 'rejected')
            _require(_uuid(identity) if has_snapshot else identity is None, 'inventory_identity')
            if has_snapshot:
                _require(identity not in known, 'duplicate_identity')
                known.add(identity)
                _require(type(entry['manifest_sha256']) is str and len(entry['manifest_sha256']) == 64 and all(c in '0123456789abcdef' for c in entry['manifest_sha256']), 'inventory_digest')
                _require(entry['quality_status'] == ('rejected' if state == 'rejected' else 'candidate') if state != 'persisting' else entry['quality_status'] in ('candidate','rejected'), 'inventory_quality')
                _require(type(entry['quality_counts']) is dict, 'inventory_counts')
            else:
                _require(all(entry[k] is None for k in ('manifest_sha256','quality_status','quality_counts')), 'inventory_metadata')
            _require(entry['failure'] == 'extraction_failed' if state == 'failed' else entry['failure'] is None, 'inventory_failure')
        return inv
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise AcquisitionError('inventory_invalid') from None


def _save(root, inv):
    path = root / 'inventory.json'
    if _exists(path):
        _safe(path, directory=False)
    # Never automatically remove abandoned temporary inventory files.
    fd, name = tempfile.mkstemp(prefix='.inventory-', dir=root)
    with os.fdopen(fd, 'wb') as handle:
        handle.write(json_bytes(inv))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(name, path)


@contextmanager
def _locked(root):
    lock = root / '.acquisition-lock'
    try:
        lock.mkdir(mode=0o700)
    except FileExistsError:
        raise AcquisitionError('acquisition_lock_exists') from None
    try:
        _require(not _exists(root / '.writer-lock'), 'snapshot_writer_lock_exists')
        _require(not any(root.glob('.inventory-*')), 'abandoned_inventory_write')
        _require(not any(root.glob('.disposition-*')), 'abandoned_disposition_write')
        staging = root / '.staging'
        if _exists(staging):
            _safe(staging, directory=True)
            _require(not any(staging.iterdir()), 'abandoned_snapshot_staging')
        yield
    finally:
        lock.rmdir()


def _metadata(candidate, window, kind):
    m = json.loads(candidate.manifest_json)
    e = ExtractionWindow(window.start_utc, window.end_exclusive_utc)
    r = m['retrieval_receipt']
    _require(m['manifest_format'] == HTTP_MANIFEST_VERSION and m['evidence_kind'] == r['kind'] == kind and r['endpoint'] == ENDPOINT, 'candidate_evidence')
    _require(m['window_start_utc'] == window.as_dict()['start_utc'] and m['window_end_exclusive_utc'] == window.as_dict()['end_exclusive_utc'] and m['request_parameters'] == e.request_parameters(), 'candidate_window')
    _require(m['extraction_status'] == 'complete' and m['quality_status'] in ('candidate', 'rejected'), 'candidate_status')
    pages = r['pages']
    _require(len(pages) == 1 and pages[0]['length'] == POLICY.page_size and pages[0]['attempts'] <= POLICY.attempts and pages[0]['decoded_bytes'] <= POLICY.page_bytes and r['decoded_bytes_read'] <= POLICY.total_bytes and m['reported_total'] <= POLICY.record_limit, 'candidate_policy')
    _require(m['quality_counts']['expected_hours'] == window.expected_hours and _uuid(m['extraction_id']), 'candidate_identity')
    return {'snapshot_id': m['extraction_id'], 'manifest_sha256': sha256(candidate.manifest_json).hexdigest(),
            'quality_status': m['quality_status'], 'quality_counts': m['quality_counts']}


def _verify(root, entry, window, kind):
    candidate = read_snapshot(root, entry['snapshot_id'])
    meta = _metadata(candidate, window, kind)
    _require(all(entry[k] == val for k, val in meta.items()), 'snapshot_inventory_mismatch')
    return candidate


def _reconcile(root, inv, *, review=False):
    entries = inv['windows']
    base = root / 'snapshots'
    actual = set()
    if _exists(base):
        _safe(base, directory=True)
        for p in base.iterdir():
            _safe(p, directory=True)
            _require(_uuid(p.name), 'unexpected_snapshot_path')
            actual.add(p.name)
    known = {e['snapshot_id'] for e in entries.values() if e['snapshot_id'] is not None}
    _require(actual <= known, 'unexpected_snapshot_identity')
    for wid, e in entries.items():
        if e['state'] in ('completed', 'rejected', 'persisting'):
            _require(e['snapshot_id'] in actual, 'missing_expected_snapshot')
            _verify(root, e, WINDOWS[wid], inv['kind'])
            if e['state'] == 'persisting':
                e['state'] = 'completed' if e['quality_status'] == 'candidate' else 'rejected'
                _save(root, inv)
    from .historical_disposition import verified_dispositions
    dispositions = verified_dispositions(root, inv)
    if not review:
        _require(all(e['state'] in ('pending', 'completed') or wid in dispositions
                     for wid,e in entries.items()), 'unresolved_window_review')
        # A removed disposition cannot cause a previously skipped window to be reacquired.
        flags = [entries[w.window_id]['state'] == 'pending' for w in PLAN]
        _require(flags == sorted(flags), 'noncontiguous_inventory')
    return dispositions


def _ids(ids):
    _require(type(ids) is tuple and 1 <= len(ids) <= MAX_BATCH and all(type(w) is str and w in WINDOWS for w in ids), 'invalid_batch')
    _require(len(set(ids)) == len(ids), 'duplicate_batch_window')
    positions = {w.window_id: i for i,w in enumerate(PLAN)}
    _require(list(ids) == sorted(ids, key=positions.__getitem__), 'unordered_batch')


async def _batch(root, ids, kind, acquire):
    _ids(ids)
    try:
        root = _root(Path(root))
        start = time.monotonic()
        with _locked(root):
            inv = _load(root, kind)
            dispositions = _reconcile(root, inv)
            # Explicitly resolved rejected IDs are not extracted again.
            pending = [w.window_id for w in PLAN if inv['windows'][w.window_id]['state'] == 'pending']
            requested = [wid for wid in ids if inv['windows'][wid]['state'] != 'completed' and wid not in dispositions]
            _require(requested == pending[:len(requested)], 'noncontiguous_batch')
            if not _exists(root / 'inventory.json'):
                _save(root, inv)
            reserved = 0
            for wid in requested:
                if reserved:
                    await asyncio.sleep(PAUSE)
                _require(time.monotonic() - start + POLICY.deadline <= BATCH_SECONDS, 'batch_time_budget')
                _require(reserved + POLICY.attempts <= MAX_BATCH * POLICY.attempts, 'batch_attempt_budget')
                entry = inv['windows'][wid]
                entry.update(state='running', reserved_attempts=POLICY.attempts)
                _save(root, inv)
                reserved += POLICY.attempts
                w = WINDOWS[wid]
                try:
                    candidate = await acquire(ExtractionWindow(w.start_utc, w.end_exclusive_utc))
                except ExtractionError:
                    entry.update(state='failed', failure='extraction_failed')
                    _save(root, inv)
                    raise AcquisitionError('extraction_failed') from None
                meta = _metadata(candidate, w, kind)
                entry.update(meta, state='persisting')
                _save(root, inv)
                identity = persist_snapshot(root, candidate)
                _require(identity == entry['snapshot_id'] and _verify(root, entry, w, kind) == candidate, 'snapshot_readback')
                entry['state'] = 'completed' if entry['quality_status'] == 'candidate' else 'rejected'
                _save(root, inv)
                _require(entry['state'] == 'completed', 'quality_rejected')
            return {'reserved_attempts': reserved, 'requested_windows': tuple(requested),
                    'completed_windows': tuple(wid for wid in ids if inv['windows'][wid]['state'] == 'completed')}
    except AcquisitionError:
        raise
    except (SnapshotError, OSError, ValueError, TypeError, KeyError, AttributeError):
        raise AcquisitionError('storage_or_candidate_review') from None


async def acquire_live_batch(root, window_ids, *, api_key, allow_live=False):
    """Explicitly gated; no injected live transport, time, policy or endpoint."""
    _require(allow_live is True, 'live_not_authorized')
    async def acquire(window):
        return await extract_live(window, api_key=api_key, allow_live=True, policy=POLICY)
    return await _batch(root, window_ids, 'live_http_retrieval', acquire)


async def acquire_mocked_batch(root, window_ids, *, api_key, transport):
    """Network-isolated testing entrypoint. Cannot write a live inventory."""
    _require(type(transport) is httpx.MockTransport, 'mock_transport_required')
    async def acquire(window):
        return await extract_mocked(window, api_key=api_key, transport=transport, policy=POLICY)
    return await _batch(root, window_ids, 'mocked_http_response', acquire)


def reconcile_inventory(root, *, kind='live_http_retrieval'):
    """Offline reconciliation only; unresolved conditions remain blocked.

    No automatic lock deletion, retry, snapshot deletion or inventory creation.
    """
    _require(kind in ('live_http_retrieval', 'mocked_http_response'), 'inventory_kind')
    try:
        root = _root(Path(root))
        with _locked(root):
            _require(_exists(root / 'inventory.json'), 'inventory_missing')
            inv = _load(root, kind)
            _reconcile(root, inv)
            return {wid: e['state'] for wid, e in inv['windows'].items()}
    except AcquisitionError:
        raise
    except (SnapshotError, OSError, ValueError, TypeError, KeyError, AttributeError):
        raise AcquisitionError('storage_or_candidate_review') from None


def inspect_resolution(root, *, kind='live_http_retrieval', review=False):
    """Verified physical inventory and sidecar digests, with no state recovery."""
    _require(kind in ('live_http_retrieval', 'mocked_http_response'), 'inventory_kind')
    try:
        root = _root(Path(root))
        with _locked(root):
            _require(_exists(root / 'inventory.json'), 'inventory_missing')
            inv = _load(root, kind)
            _require(all(e['state'] in ('pending','completed','rejected') for e in inv['windows'].values()),
                     'unresolved_window_review')
            dispositions = _reconcile(root, inv, review=review)
            return inv, dispositions
    except AcquisitionError:
        raise
    except (SnapshotError, OSError, ValueError, TypeError, KeyError, AttributeError):
        raise AcquisitionError('storage_or_candidate_review') from None
