from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
from uuid import uuid4

import pytest

from grid_demand.eia_source import ExtractionWindow, SuppliedPage, adapt_pages, json_bytes
from grid_demand.provenance import build_snapshot_candidate, sha256_hex
from grid_demand import snapshot_store as store

START = datetime(2024, 3, 10, 7, tzinfo=timezone.utc)
STAMP = datetime(2026, 11, 21, 21, tzinfo=timezone.utc)


def row(hour=START, value='1000', **extra):
    return {'period': hour.strftime('%Y-%m-%dT%H'), 'respondent': 'PJM',
            'type': 'D', 'value-units': 'megawatthours', 'value': value, **extra}


def candidate(rows=None, identity=None, time=STAMP):
    rows = [row(), row(START + timedelta(hours=1))] if rows is None else rows
    window = ExtractionWindow(START, START + timedelta(hours=2))
    pages = tuple(SuppliedPage(i, 1, {'apiVersion': '2.1', 'response': {
        'total': len(rows), 'data': [r]}}) for i, r in enumerate(rows))
    if not pages:
        pages = (SuppliedPage(0, 1, {'response': {'total': 0, 'data': []}}),)
    return build_snapshot_candidate(adapt_pages(window, pages),
                                    extraction_id=identity or str(uuid4()), extracted_at_utc=time)


def change_manifest(c, **changes):
    m = json.loads(c.manifest_json)
    m.update(changes)
    return replace(c, manifest_json=json_bytes(m))


def saved(root, c=None):
    c = candidate() if c is None else c
    identity = store.persist_snapshot(root, c)
    return c, identity, root / 'snapshots' / identity


def test_round_trip(tmp_path):
    c, identity, path = saved(tmp_path)
    assert identity == json.loads(c.manifest_json)['extraction_id']
    assert store.read_snapshot(tmp_path, identity) == c
    for name, value in zip(store.ARTIFACTS, (c.raw_records_json, c.canonical_records_json, c.manifest_json)):
        assert (path / name).read_bytes() == value
        assert json.loads((path / store.INTEGRITY).read_bytes())['artifacts'][name] == {
            'size_bytes': len(value), 'sha256': sha256_hex(value)}
    assert not list((tmp_path / '.staging').iterdir())
    assert not (tmp_path / '.writer-lock').exists()


@pytest.mark.parametrize('rows,status', [([row(value=None), row(START + timedelta(hours=1))], 'candidate'),
                                        ([row(), row()], 'rejected'), ([row(value='NaN')], 'rejected'),
                                        ([None], 'rejected'), ([], 'rejected')])
def test_quality_separate(tmp_path, rows, status):
    c, identity, _ = saved(tmp_path, candidate(rows))
    assert json.loads(c.manifest_json)['quality_status'] == status
    assert store.read_snapshot(tmp_path, identity) == c


def test_revision_and_identical_repeat(tmp_path):
    a, aid, _ = saved(tmp_path)
    b, bid, _ = saved(tmp_path, candidate(time=STAMP + timedelta(hours=1)))
    c, cid, _ = saved(tmp_path, candidate([row(value='2000'), row(START + timedelta(hours=1))]))
    assert len({aid, bid, cid}) == 3
    assert a.raw_records_json == b.raw_records_json != c.raw_records_json
    assert [store.read_snapshot(tmp_path, i) for i in (aid, bid, cid)] == [a, b, c]


def test_collision_preserves_prior(tmp_path):
    c, identity, path = saved(tmp_path)
    before = {p.name: p.read_bytes() for p in path.iterdir()}
    with pytest.raises(store.SnapshotConflict):
        store.persist_snapshot(tmp_path, candidate([row(value='999')], identity=identity))
    assert {p.name: p.read_bytes() for p in path.iterdir()} == before
    assert store.read_snapshot(tmp_path, identity) == c


@pytest.mark.parametrize('name', (*store.ARTIFACTS, store.INTEGRITY))
@pytest.mark.parametrize('operation', ['missing', 'corrupt'])
def test_reject_missing_or_corrupt(tmp_path, name, operation):
    _, identity, path = saved(tmp_path)
    p = path / name
    if operation == 'missing':
        p.unlink()
    else:
        p.write_bytes(p.read_bytes() + b'!')
    with pytest.raises(store.SnapshotError):
        store.read_snapshot(tmp_path, identity)


@pytest.mark.parametrize('changes', [{'extraction_status': 'partial'}, {'quality_status': 'accepted'},
    {'schema_version': 'future'}, {'serialization_version': 'future'}, {'raw_sha256': '0'*64},
    {'reported_total': 999}, {'received_count': True}, {'pages': []},
    {'point_in_time_availability_established': True}, {'request_parameters': {'api_key': 'synthetic-secret'}},
    {'extra': 'unexpected'}, {'extraction_id': '../unsafe'}])
def test_manifest_rejected_before_write(tmp_path, changes):
    with pytest.raises(store.SnapshotError):
        store.persist_snapshot(tmp_path, change_manifest(candidate(), **changes))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('field,value', [('raw_records_json', b'[]'), ('canonical_records_json', b'{}'),
                                        ('manifest_json', b'{"x":1,"x":2}'), ('manifest_json', b'{'),
                                        ('raw_records_json', bytearray(b'[]'))])
def test_candidate_malformed(tmp_path, field, value):
    with pytest.raises(store.SnapshotError):
        store.persist_snapshot(tmp_path, replace(candidate(), **{field: value}))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('identity', ['../x', '..', '/tmp/x', 'C:\\temp', 'a/b', '', None, str(uuid4()).upper()])
def test_unsafe_identity(tmp_path, identity):
    with pytest.raises(store.SnapshotError):
        store.read_snapshot(tmp_path, identity)


@pytest.mark.parametrize('extra', [{'api_key': 'synthetic-secret'}, {'nested': {'Authorization': 'x'}},
                                   {'note': 'https://example.invalid/?api_key=synthetic-secret'}, {'request': {}}])
def test_secret_patterns(tmp_path, extra):
    with pytest.raises(store.SnapshotError) as err:
        store.persist_snapshot(tmp_path, candidate([row(**extra)]))
    assert 'synthetic-secret' not in str(err.value)
    assert not list(tmp_path.iterdir())


def test_extra_file(tmp_path):
    _, identity, path = saved(tmp_path)
    (path / 'extra').write_text('unexpected')
    with pytest.raises(store.SnapshotError):
        store.read_snapshot(tmp_path, identity)


@pytest.mark.parametrize('changed', ['storage_version', 'snapshot_id'])
def test_integrity_index_metadata(tmp_path, changed):
    _, identity, path = saved(tmp_path)
    p = path / store.INTEGRITY
    index = json.loads(p.read_bytes())
    index[changed] = 'invalid'
    p.write_bytes(json_bytes(index))
    with pytest.raises(store.SnapshotError):
        store.read_snapshot(tmp_path, identity)


def test_recomputed_index_does_not_hide_inconsistent_manifest(tmp_path):
    c, identity, path = saved(tmp_path)
    altered = change_manifest(c, quality_status='accepted')
    data = dict(zip(store.ARTIFACTS, (altered.raw_records_json, altered.canonical_records_json, altered.manifest_json)))
    (path / 'manifest.json').write_bytes(altered.manifest_json)
    (path / store.INTEGRITY).write_bytes(store._integrity(identity, data))
    with pytest.raises(store.SnapshotError):
        store.read_snapshot(tmp_path, identity)


def test_abandoned_staging_ignored(tmp_path):
    c = candidate()
    identity = json.loads(c.manifest_json)['extraction_id']
    abandoned = tmp_path / '.staging' / identity
    abandoned.mkdir(parents=True)
    (abandoned / 'raw_records.json').write_bytes(c.raw_records_json)
    with pytest.raises(store.SnapshotError):
        store.read_snapshot(tmp_path, identity)
    assert store.persist_snapshot(tmp_path, c) == identity
    assert abandoned.exists()


def test_existing_lock_preserved(tmp_path):
    lock = tmp_path / '.writer-lock'
    lock.mkdir()
    with pytest.raises(store.SnapshotConflict):
        store.persist_snapshot(tmp_path, candidate())
    assert lock.is_dir()
    assert not (tmp_path / 'snapshots').exists()


@pytest.mark.parametrize('phase', ['write', 'promotion'])
def test_failure_before_promotion(tmp_path, monkeypatch, phase):
    a, aid, _ = saved(tmp_path)
    abandoned = tmp_path / '.staging' / 'abandoned'
    abandoned.mkdir()
    c = candidate()
    identity = json.loads(c.manifest_json)['extraction_id']
    def fail(*args):
        raise OSError('injected')
    if phase == 'write':
        original = store._write
        def partial(path, content):
            if path.name == 'canonical_records.json':
                path.write_bytes(b'partial')
                fail()
            original(path, content)
        monkeypatch.setattr(store, '_write', partial)
    else:
        monkeypatch.setattr(store.os, 'rename', fail)
    with pytest.raises(store.SnapshotError):
        store.persist_snapshot(tmp_path, c)
    assert not (tmp_path / 'snapshots' / identity).exists()
    assert list((tmp_path / '.staging').iterdir()) == [abandoned]
    assert not (tmp_path / '.writer-lock').exists()
    assert store.read_snapshot(tmp_path, aid) == a


def test_post_promotion_failure_retains_artifact(tmp_path, monkeypatch):
    c = candidate()
    identity = json.loads(c.manifest_json)['extraction_id']
    original = store._verified
    def fail_final(path, snapshot_id):
        if path.parent.name == 'snapshots':
            raise OSError('injected')
        return original(path, snapshot_id)
    with monkeypatch.context() as patch:
        patch.setattr(store, '_verified', fail_final)
        with pytest.raises(store.SnapshotError):
            store.persist_snapshot(tmp_path, c)
    assert store.read_snapshot(tmp_path, identity) == c
    with pytest.raises(store.SnapshotConflict):
        store.persist_snapshot(tmp_path, c)


def test_git_root_refused(tmp_path):
    (tmp_path / '.git').mkdir()
    root = tmp_path / 'nested'
    root.mkdir()
    with pytest.raises(store.SnapshotError):
        store.persist_snapshot(root, candidate())
    assert not list(root.iterdir())


@pytest.mark.parametrize('kind', ['root', 'staging', 'snapshots', 'artifact'])
def test_symlink_refused(tmp_path, kind):
    root = tmp_path / 'root'
    root.mkdir()
    target = tmp_path / 'target'
    target.mkdir()
    if kind == 'artifact':
        c, identity, path = saved(root)
        original = path / 'raw_records.json'
        external = target / 'raw.json'
        external.write_bytes(original.read_bytes())
        original.unlink()
        link, destination = original, external
    else:
        link = tmp_path / 'link' if kind == 'root' else root / ('.staging' if kind == 'staging' else 'snapshots')
        destination = target
    try:
        link.symlink_to(destination, target_is_directory=kind != 'artifact')
    except (OSError, NotImplementedError):
        pytest.skip('symlink creation unavailable on this host')
    with pytest.raises(store.SnapshotError):
        if kind == 'artifact':
            store.read_snapshot(root, identity)
        else:
            store.persist_snapshot(link if kind == 'root' else root, candidate())
    assert set(target.iterdir()) == ({external} if kind == 'artifact' else set())


def test_hardlink_refused(tmp_path):
    _, identity, path = saved(tmp_path)
    try:
        os.link(path / 'raw_records.json', tmp_path / 'alias')
    except (OSError, NotImplementedError):
        pytest.skip('hardlink creation unavailable on this host')
    with pytest.raises(store.SnapshotError):
        store.read_snapshot(tmp_path, identity)


def test_staging_verification_failure_isolated(tmp_path, monkeypatch):
    c = candidate()
    identity = json.loads(c.manifest_json)['extraction_id']
    original = store._write
    def damage(path, data):
        original(path, data)
        if path.name == 'manifest.json':
            path.write_bytes(b'{}')
    monkeypatch.setattr(store, '_write', damage)
    with pytest.raises(store.SnapshotError):
        store.persist_snapshot(tmp_path, c)
    assert not (tmp_path / 'snapshots' / identity).exists()
    assert not list((tmp_path / '.staging').iterdir())


def test_identity_directory_mismatch(tmp_path):
    _, identity, path = saved(tmp_path)
    other = str(uuid4())
    path.rename(path.parent / other)
    with pytest.raises(store.SnapshotError):
        store.read_snapshot(tmp_path, other)


def test_existing_empty_final_directory_not_replaced(tmp_path):
    c = candidate()
    identity = json.loads(c.manifest_json)['extraction_id']
    path = tmp_path / 'snapshots' / identity
    path.mkdir(parents=True)
    with pytest.raises(store.SnapshotConflict):
        store.persist_snapshot(tmp_path, c)
    assert path.is_dir() and not list(path.iterdir())


def test_rehashed_raw_canonical_inconsistency(tmp_path):
    c, identity, path = saved(tmp_path)
    changed = candidate([row(value='999')], identity=identity)
    # A changed canonical artifact and matching outer and inner hashes still
    # cannot replace the canonical artifact derived from the original raw rows.
    altered = change_manifest(c, canonical_sha256=sha256_hex(changed.canonical_records_json))
    data = dict(zip(store.ARTIFACTS, (c.raw_records_json, changed.canonical_records_json, altered.manifest_json)))
    for name, content in data.items():
        (path / name).write_bytes(content)
    (path / store.INTEGRITY).write_bytes(store._integrity(identity, data))
    with pytest.raises(store.SnapshotError):
        store.read_snapshot(tmp_path, identity)
