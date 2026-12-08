"""Synthetic offline disposition evidence; no real credentials or requests."""
import json
from datetime import datetime, timezone

import pytest

from grid_demand import historical_acquisition as ac, historical_disposition as hd
from grid_demand.eia_source import json_bytes
from test_grid_demand_historical_acquisition import runner, run, FIRST, SECOND, read
from test_grid_demand_eia_http import no_network

KIND = 'mocked_http_response'


def write_report(root, wid=FIRST, index=1, before=None, prefix=()):
    inv = read(root)
    entry = inv['windows'][wid]
    ids = list(prefix) + [wid]
    from collections import Counter
    before = hd.digest(json_bytes(ac._initial(KIND))) if before is None else before
    start = {'event':'start', 'batch':index, 'kind':KIND, 'report_version':hd.REPORT_VERSION,
             'plan_sha256':inv['plan_sha256'], 'window_ids':ids, 'inventory_before_sha256':before,
             'expected_hours':sum(ac.WINDOWS[w].expected_hours for w in ids), 'max_reserved_attempts':4*len(ids)}
    finish = {'event':'finish','batch':index,'kind':KIND,'report_version':hd.REPORT_VERSION,
              'status':'stop_for_review','post_execution_integrity':'PASS',
              'coordinator_stop_code':'quality_rejected','failed_stage':'coordinator_live_batch',
              'exception_type':'AcquisitionError','rejected_window':wid,'completed_prefix':list(prefix),
              'rejected_entry_sha256':hd.digest(json_bytes(entry)),
              'observed_inventory_sha256':hd.digest((root/'inventory.json').read_bytes()),
              'observed_inventory_states':dict(Counter(e['state'] for e in inv['windows'].values())),
              'finished_at_utc':datetime.now(timezone.utc).isoformat()}
    path = hd.report_path(root,index)
    path.write_text('\n'.join(json.dumps(x) for x in (start,finish))+'\n',encoding='utf-8')
    return path


@pytest.fixture
def rejected(runner,tmp_path):
    root = tmp_path/'store'; root.mkdir()
    with pytest.raises(ac.AcquisitionError,match='quality_rejected'):
        run(runner,root,(FIRST,),[],missing=True,null=True)
    report = write_report(root)
    return root, report


def approve(root):
    p = hd.prepare(root,FIRST,1,kind=KIND)
    return hd.persist(root,FIRST,1,authorization=hd.approval_token(p),kind=KIND)


def test_eligible_exact_labels_and_preservation(rejected):
    root, report = rejected
    inv = read(root); snap = root/'snapshots'/inv['windows'][FIRST]['snapshot_id']
    original = {p:p.read_bytes() for p in [root/'inventory.json',report,*snap.iterdir()]}
    p = hd.prepare(root,FIRST,1,kind=KIND)
    assert p['quality_counts']['valid_hours'] == 166
    assert p['missing_labels_utc'] == ['2021-12-07T23:00:00Z']
    assert p['null_labels_utc'] == ['2021-12-01T00:00:00Z']
    assert not (root/'dispositions').exists()
    digest = approve(root)
    assert ac.inspect_resolution(root,kind=KIND)[1] == {FIRST:digest}
    assert ac.reconcile_inventory(root,kind=KIND)[FIRST] == 'rejected'
    assert all(path.read_bytes() == data for path,data in original.items())
    assert json.loads((root/'dispositions'/f'{FIRST}.json').read_bytes())['proposal'] == p


@pytest.mark.parametrize('token',[None,'APPROVE','APPROVE DISPOSITION WARMUP-001 '+'0'*64,True])
def test_missing_or_incorrect_authorization(rejected,token):
    root,_ = rejected
    with pytest.raises(hd.DispositionError,match='not_authorized'):
        hd.persist(root,FIRST,1,authorization=token,kind=KIND)
    assert not (root/'dispositions').exists()


def test_conflict_preserved(rejected):
    root,_ = rejected
    p = hd.prepare(root,FIRST,1,kind=KIND); approve(root)
    path = root/'dispositions'/f'{FIRST}.json'; original = path.read_bytes()
    with pytest.raises(hd.DispositionError):
        hd.persist(root,FIRST,1,authorization=hd.approval_token(p),kind=KIND)
    assert path.read_bytes() == original


@pytest.mark.parametrize('damage',['report','manifest','raw','canonical','missing_report','counter','missing_labels','null_labels','wrong_approval','orphan','staging','lock','clock','unknown_field'])
def test_tamper_fails_closed(rejected,damage):
    root,report = rejected
    approve(root)
    inv=read(root); entry=inv['windows'][FIRST]; snap=root/'snapshots'/entry['snapshot_id']
    path=root/'dispositions'/f'{FIRST}.json'; d=json.loads(path.read_bytes())
    if damage == 'report': report.write_bytes(report.read_bytes()+b' ')
    elif damage == 'missing_report': report.unlink()
    elif damage in ('manifest','raw','canonical'):
        target=snap/({'manifest':'manifest.json','raw':'raw_records.json','canonical':'canonical_records.json'}[damage]); target.write_bytes(b'{}')
    elif damage == 'orphan': path.rename(root/'dispositions'/f'{SECOND}.json')
    elif damage == 'staging': (root/'.disposition-abandoned').write_bytes(b'partial')
    elif damage == 'lock': (root/'.acquisition-lock').mkdir()
    elif damage == 'counter': d['proposal']['quality_counts']['valid_hours'] = 100; path.write_bytes(json_bytes(d))
    elif damage == 'missing_labels': d['proposal']['missing_labels_utc'] = []; path.write_bytes(json_bytes(d))
    elif damage == 'null_labels': d['proposal']['null_labels_utc'] = []; path.write_bytes(json_bytes(d))
    elif damage == 'wrong_approval': d['approval_token'] = 'wrong'; path.write_bytes(json_bytes(d))
    elif damage == 'clock': d['disposed_at_utc'] = '2000-01-01T00:00:00Z'; path.write_bytes(json_bytes(d))
    elif damage == 'unknown_field': d['unknown'] = 1; path.write_bytes(json_bytes(d))
    with pytest.raises(ac.AcquisitionError): ac.inspect_resolution(root,kind=KIND)
    assert read(root)['windows'][FIRST]['state'] == 'rejected'


def test_interrupted_write_preserved(rejected,monkeypatch):
    root,_=rejected; p=hd.prepare(root,FIRST,1,kind=KIND)
    def fail(*args): raise OSError('synthetic promotion failure')
    monkeypatch.setattr(hd.os,'rename',fail)
    with pytest.raises(OSError): hd.persist(root,FIRST,1,authorization=hd.approval_token(p),kind=KIND)
    assert (root/f'.disposition-{FIRST}').is_file()
    with pytest.raises(ac.AcquisitionError): ac.inspect_resolution(root,kind=KIND)


def test_live_disposition_cannot_use_mock_inventory(rejected):
    root,_=rejected
    with pytest.raises(ac.AcquisitionError): hd.prepare(root,FIRST,1)


def test_legacy_report_not_generic(rejected):
    root,report=rejected
    start,finish=map(json.loads,report.read_text().splitlines()); start.pop('report_version'); finish.pop('report_version')
    report.write_text('\n'.join(map(json.dumps,(start,finish)))+'\n')
    with pytest.raises(hd.DispositionError,match='legacy_binding'): hd.prepare(root,FIRST,1,kind=KIND)
