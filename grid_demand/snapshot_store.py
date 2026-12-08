"""Local, cooperating-writer snapshot storage for supported EIA candidates.

Trust boundary: a privately controlled existing root outside a Git worktree.
No HTTP, credential input, retention, hostile concurrent filesystem protection,
cryptographic authentication, or power-loss durability guarantee.
"""
from contextlib import contextmanager
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
from uuid import UUID

from .eia_source import ExtractionWindow, SuppliedPage, adapt_pages, json_bytes, MAX_PAGES
from .provenance import (SnapshotCandidate, build_snapshot_candidate, sha256_hex,
                         HTTP_MANIFEST_VERSION, _build_http_candidate)

STORAGE_VERSION = 'local-snapshot-v1'
ARTIFACTS = ('raw_records.json', 'canonical_records.json', 'manifest.json')
INTEGRITY = 'integrity.json'
_SECRET_KEYS = {'apikey', 'authorization', 'accesstoken', 'refreshtoken',
                'token', 'password', 'secret', 'clientsecret', 'credential',
                'credentials', 'request', 'requestecho', 'requesturl'}
_SECRET_TEXT = re.compile(r'(?i)(?:api[_-]?key|access[_-]?token|password|client[_-]?secret|authorization)\s*[:=]|\bbearer\s+\S|https?://[^\s]*[?&](?:token|key|secret)=')


class SnapshotError(ValueError):
    """Snapshot refused; messages never embed source records or credentials."""


class SnapshotConflict(SnapshotError):
    """Snapshot identity exists or cooperating writer lock is unavailable."""


def _identity(value: object) -> str:
    try:
        if type(value) is str and str(UUID(value)) == value:
            return value
    except ValueError:
        pass
    raise SnapshotError('invalid canonical snapshot UUID')


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise SnapshotError('duplicate JSON member')
        out[key] = value
    return out


def _load(content: bytes):
    if type(content) is not bytes:
        raise SnapshotError('artifact must be immutable bytes')
    try:
        value = json.loads(content, object_pairs_hook=_pairs)
        if json_bytes(value) != content:
            raise SnapshotError('artifact is not project-encoded JSON')
        return value
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise SnapshotError('invalid or noncanonical artifact JSON') from None


def _screen(value):
    """Conservative credential-pattern rejection, not general secret detection."""
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = re.sub(r'[^a-z0-9]', '', key.lower())
            if normalized in _SECRET_KEYS or _SECRET_TEXT.search(key):
                raise SnapshotError('credential-like or request-echo field refused')
            _screen(item)
    elif isinstance(value, list):
        for item in value:
            _screen(item)
    elif isinstance(value, str) and _SECRET_TEXT.search(value):
        raise SnapshotError('credential-like text refused')


def _validate(candidate: SnapshotCandidate) -> str:
    """Rebuild solely for checking, never replace the candidate bytes."""
    if not isinstance(candidate, SnapshotCandidate):
        raise SnapshotError('expected SnapshotCandidate')
    try:
        raw = _load(candidate.raw_records_json)
        manifest = _load(candidate.manifest_json)
        _load(candidate.canonical_records_json)
        if type(raw) is not list or type(manifest) is not dict:
            raise SnapshotError('invalid artifact shape')
        _screen(raw)
        _screen(manifest)
        identity = _identity(manifest['extraction_id'])
        if manifest['extraction_status'] != 'complete':
            raise SnapshotError('extraction not complete')
        def timestamp(key):
            return datetime.fromisoformat(manifest[key])
        window = ExtractionWindow(timestamp('window_start_utc'), timestamp('window_end_exclusive_utc'))
        pages = manifest['pages']
        if type(pages) is not list or not 1 <= len(pages) <= MAX_PAGES:
            raise SnapshotError('invalid page metadata')
        supplied = []
        for p in pages:
            offset, length, received = p['offset'], p['length'], p['received']
            if any(type(x) is not int or x < 0 for x in (offset, length, received)):
                raise SnapshotError('invalid page range')
            supplied.append(SuppliedPage(offset, length, {
                'apiVersion': manifest['api_version'],
                'response': {'total': manifest['reported_total'],
                             'data': raw[offset:offset + received]}}))
        adapted = adapt_pages(window, supplied)
        if 'manifest_format' not in manifest:
            rebuilt = build_snapshot_candidate(adapted, extraction_id=identity,
                                                extracted_at_utc=timestamp('extracted_at_utc'))
        elif manifest['manifest_format'] == HTTP_MANIFEST_VERSION:
            rebuilt = _build_http_candidate(adapted, extraction_id=identity,
                                            extracted_at_utc=timestamp('extracted_at_utc'),
                                            receipt=manifest['retrieval_receipt'])
        else:
            raise SnapshotError('unsupported manifest format')
        if candidate != rebuilt:
            raise SnapshotError('candidate differs from reconstructed provenance')
        return identity
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError, AttributeError):
        raise SnapshotError('candidate failed source/provenance validation') from None


def _exists(path: Path) -> bool:
    try:
        path.lstat()
        return True
    except FileNotFoundError:
        return False


def _safe(path: Path, *, directory: bool) -> None:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 1024):
        raise SnapshotError('path redirection refused')
    if directory and not stat.S_ISDIR(info.st_mode):
        raise SnapshotError('expected directory')
    if not directory and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
        raise SnapshotError('expected unlinked regular artifact file')


def _root(root: Path) -> Path:
    path = Path(root)
    if not path.is_absolute() or '..' in path.parts:
        raise SnapshotError('root must be an absolute existing private directory')
    for part in (*reversed(path.parents), path):
        _safe(part, directory=True)
        if _exists(part / '.git') or part.name.lower() == '.git':
            raise SnapshotError('root must be outside Git worktrees')
    return path


def _mkdir(path: Path) -> None:
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass
    _safe(path, directory=True)


@contextmanager
def _writer(root: Path):
    lock = root / '.writer-lock'
    try:
        lock.mkdir(mode=0o700)
    except FileExistsError:
        raise SnapshotConflict('writer lock already exists; no automatic recovery') from None
    try:
        yield
    finally:
        # Never remove an existing lock owned by a different operation.
        lock.rmdir()


def _files(candidate: SnapshotCandidate) -> dict[str, bytes]:
    return dict(zip(ARTIFACTS, (candidate.raw_records_json,
                               candidate.canonical_records_json, candidate.manifest_json)))


def _integrity(identity: str, files: dict[str, bytes]) -> bytes:
    return json_bytes({'storage_version': STORAGE_VERSION, 'snapshot_id': identity,
                       'artifacts': {name: {'size_bytes': len(data), 'sha256': sha256_hex(data)}
                                     for name, data in files.items()}})


def _write(path: Path, data: bytes) -> None:
    # Exclusive creation, flush and file sync; no directory/power-loss guarantee.
    with path.open('xb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _verified(directory: Path, identity: str) -> SnapshotCandidate:
    _safe(directory, directory=True)
    if {p.name for p in directory.iterdir()} != set(ARTIFACTS) | {INTEGRITY}:
        raise SnapshotError('unexpected or missing snapshot artifact')
    data = {}
    for name in (*ARTIFACTS, INTEGRITY):
        path = directory / name
        _safe(path, directory=False)
        data[name] = path.read_bytes()
    index = data.pop(INTEGRITY)
    _load(index)
    if index != _integrity(identity, data):
        raise SnapshotError('snapshot integrity metadata mismatch')
    candidate = SnapshotCandidate(*(data[name] for name in ARTIFACTS))
    if _validate(candidate) != identity:
        raise SnapshotError('snapshot identity mismatch')
    return candidate


def read_snapshot(root: Path, snapshot_id: str) -> SnapshotCandidate:
    """Return verified immutable bytes; staging is never a read namespace."""
    identity = _identity(snapshot_id)
    try:
        base = _root(root) / 'snapshots'
        _safe(base, directory=True)
        return _verified(base / identity, identity)
    except OSError:
        raise SnapshotError('snapshot read failed') from None


def persist_snapshot(root: Path, candidate: SnapshotCandidate) -> str:
    """Persist once under the extraction UUID; return only after verification.

    Cooperating writers must use this lock. A stale lock blocks future writes.
    After a post-promotion failure, the final directory is retained for review.
    No automatic deletion of final or previously abandoned directories.
    """
    identity = _validate(candidate)
    promoted = False
    try:
        root = _root(root)
        with _writer(root):
            staging, final = root / '.staging', root / 'snapshots'
            _mkdir(staging)
            _mkdir(final)
            if staging.stat().st_dev != final.stat().st_dev:
                raise SnapshotError('staging and destination must share a filesystem')
            destination = final / identity
            if _exists(destination):
                raise SnapshotConflict('snapshot identity already exists')
            temporary = Path(tempfile.mkdtemp(prefix='write-', dir=staging))
            try:
                data = _files(candidate)
                for name, content in data.items():
                    _write(temporary / name, content)
                _write(temporary / INTEGRITY, _integrity(identity, data))
                if _verified(temporary, identity) != candidate:
                    raise SnapshotError('staged snapshot differs from input')
                if _exists(destination):
                    raise SnapshotConflict('snapshot identity already exists')
                # Same-filesystem rename under the cooperating writer lock.
                # No claim of protection from out-of-protocol concurrent writers.
                os.rename(temporary, destination)
                promoted = True
                if _verified(destination, identity) != candidate:
                    raise SnapshotError('promoted snapshot differs from input')
            finally:
                if not promoted and _exists(temporary):
                    shutil.rmtree(temporary)
        return identity
    except SnapshotError:
        if promoted:
            raise SnapshotError('post-promotion verification failed; final directory retained') from None
        raise
    except OSError:
        if promoted:
            raise SnapshotError('post-promotion operation failed; final directory retained') from None
        raise SnapshotError('snapshot write failed') from None
