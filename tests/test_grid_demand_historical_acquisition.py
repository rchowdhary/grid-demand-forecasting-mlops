"""No network, no real credential; use accepted HTTPX mocked extraction."""
from datetime import timedelta
import json
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from grid_demand import historical_acquisition as ac
from grid_demand.eia_source import json_bytes
from test_grid_demand_eia_http import no_network

KEY = 'synthetic-only-key-no-real-credentials'
FIRST = 'WARMUP-001'
SECOND = 'WARMUP-002'


@pytest.fixture
def runner(no_network, monkeypatch):
    # No wall-clock waits in orchestration tests; record inter-window pacing.
    pauses = []
    async def pause(n):
        pauses.append(n)
    # Replace coordinator's module reference, not asyncio.sleep globally.
    from types import SimpleNamespace
    monkeypatch.setattr(ac, 'asyncio', SimpleNamespace(sleep=pause))
    return no_network, pauses


def read(root):
    return json.loads((root / 'inventory.json').read_bytes())


def save(root, inv):
    (root / 'inventory.json').write_bytes(json_bytes(inv))


def transport(calls, *, null=False, missing=False, status=200):
    def handler(req):
        calls.append(req.url.params['start'])
        from datetime import datetime
        from datetime import timezone
        a = datetime.fromisoformat(req.url.params['start']).replace(tzinfo=timezone.utc)
        b = datetime.fromisoformat(req.url.params['end']).replace(tzinfo=timezone.utc)
        n = (b-a)//timedelta(hours=1)+1
        rows = [{'period':(a+timedelta(hours=i)).strftime('%Y-%m-%dT%H'), 'respondent':'PJM', 'type':'D', 'value-units':'megawatthours', 'value':None if null and i==0 else '1000'} for i in range(n-int(missing))]
        return httpx.Response(status, json={'apiVersion':'2.1','response':{'total':len(rows),'data':rows}})
    return httpx.MockTransport(handler)


def run(runner, root, ids, calls, **kwargs):
    return runner[0].run(ac.acquire_mocked_batch(root, ids, api_key=KEY, transport=transport(calls, **kwargs)))


def test_two_windows_and_skip(runner,tmp_path):
    calls=[]
    out=run(runner,tmp_path,(FIRST,SECOND),calls)
    assert out['reserved_attempts']==8 and len(calls)==2 and runner[1]==[2]
    inv=read(tmp_path)
    for wid in (FIRST,SECOND):
        e=inv['windows'][wid]
        assert e['state']=='completed' and e['quality_counts']['valid_hours']==168
        assert e['reserved_attempts']==4
        assert len(list((tmp_path/'snapshots'/e['snapshot_id']).iterdir()))==4
    assert inv['kind']=='mocked_http_response'
    assert KEY not in (tmp_path/'inventory.json').read_text()
    out=run(runner,tmp_path,(FIRST,SECOND),calls)
    assert out['reserved_attempts']==0 and len(calls)==2


@pytest.mark.parametrize('ids',[(),(SECOND,),(FIRST,FIRST),(SECOND,FIRST),('NOPE',),tuple(w.window_id for w in ac.PLAN[:11])])
def test_bad_batches(runner,tmp_path,ids):
    calls=[]
    with pytest.raises(ac.AcquisitionError): run(runner,tmp_path,ids,calls)
    assert not calls


def test_gate(runner,tmp_path):
    with pytest.raises(ac.AcquisitionError,match='live_not_authorized'):
        runner[0].run(ac.acquire_live_batch(tmp_path,(FIRST,),api_key=KEY))
    assert not list(tmp_path.iterdir())


def test_mock_live_separation(runner,tmp_path):
    run(runner,tmp_path,(FIRST,),[])
    with pytest.raises(ac.AcquisitionError):
        runner[0].run(ac.acquire_live_batch(tmp_path,(SECOND,),api_key=KEY,allow_live=True))


def test_null_preserved(runner,tmp_path):
    run(runner,tmp_path,(FIRST,),[],null=True)
    e=read(tmp_path)['windows'][FIRST]
    assert e['state']=='completed' and e['quality_counts']['null_hours']==1


def test_rejected_retained_and_blocks(runner,tmp_path):
    calls=[]
    with pytest.raises(ac.AcquisitionError,match='quality_rejected'):
        run(runner,tmp_path,(FIRST,SECOND),calls,missing=True)
    e=read(tmp_path)['windows'][FIRST]
    assert e['state']=='rejected' and e['quality_counts']['missing_hours']==1
    assert (tmp_path/'snapshots'/e['snapshot_id']).is_dir()
    with pytest.raises(ac.AcquisitionError): run(runner,tmp_path,(FIRST,SECOND),calls)
    assert len(calls)==1


def test_failed_reservation_retained(runner,tmp_path):
    calls=[]
    with pytest.raises(ac.AcquisitionError,match='extraction_failed'):
        run(runner,tmp_path,(FIRST,SECOND),calls,status=401)
    e=read(tmp_path)['windows'][FIRST]
    assert e['state']=='failed' and e['reserved_attempts']==4
    with pytest.raises(ac.AcquisitionError): run(runner,tmp_path,(FIRST,),calls)
    assert len(calls)==1


def test_recover_after_promotion(runner,tmp_path,monkeypatch):
    calls=[]
    original=ac.persist_snapshot
    def fail_after(root,candidate):
        identity=json.loads(candidate.manifest_json)['extraction_id']
        e=read(root)['windows'][FIRST]
        assert e['state']=='persisting' and e['snapshot_id']==identity
        original(root,candidate)
        raise ac.SnapshotError('simulated interruption after promotion')
    monkeypatch.setattr(ac,'persist_snapshot',fail_after)
    with pytest.raises(ac.AcquisitionError): run(runner,tmp_path,(FIRST,),calls)
    assert read(tmp_path)['windows'][FIRST]['state']=='persisting'
    states=ac.reconcile_inventory(tmp_path,kind='mocked_http_response')
    assert states[FIRST]=='completed'
    run(runner,tmp_path,(FIRST,),calls)
    assert len(calls)==1


def test_missing_persisted_snapshot_blocks(runner,tmp_path,monkeypatch):
    calls=[]
    def fail(*args): raise ac.SnapshotError('before promotion')
    monkeypatch.setattr(ac,'persist_snapshot',fail)
    with pytest.raises(ac.AcquisitionError): run(runner,tmp_path,(FIRST,),calls)
    with pytest.raises(ac.AcquisitionError): run(runner,tmp_path,(FIRST,),calls)
    assert len(calls)==1


@pytest.mark.parametrize('name',['.writer-lock','.acquisition-lock','.inventory-abandoned','.staging'])
def test_stale_state_blocks(runner,tmp_path,name):
    p=tmp_path/name
    p.mkdir()
    if name=='.staging': (p/'write-abandoned').mkdir()
    calls=[]
    with pytest.raises(ac.AcquisitionError): run(runner,tmp_path,(FIRST,),calls)
    assert p.exists() and not calls


@pytest.mark.parametrize('damage',['plan','corrupt','orphan','running','metadata','missing_inventory'])
def test_tamper_stops(runner,tmp_path,damage):
    calls=[]
    run(runner,tmp_path,(FIRST,),calls)
    inv=read(tmp_path); e=inv['windows'][FIRST]
    if damage=='plan': inv['plan_sha256']='0'*64; save(tmp_path,inv)
    elif damage=='corrupt': (tmp_path/'snapshots'/e['snapshot_id']/'raw_records.json').write_bytes(b'[]')
    elif damage=='orphan': (tmp_path/'snapshots'/str(uuid4())).mkdir()
    elif damage=='running': inv['windows'][SECOND].update(state='running',reserved_attempts=4); save(tmp_path,inv)
    elif damage=='metadata': e['manifest_sha256']='0'*64; save(tmp_path,inv)
    else: (tmp_path/'inventory.json').unlink()
    with pytest.raises(ac.AcquisitionError): run(runner,tmp_path,(SECOND,),calls)
    assert len(calls)==1


def test_batch_budget(runner,tmp_path,monkeypatch):
    from types import SimpleNamespace
    times=iter([0,1490])
    monkeypatch.setattr(ac,'time',SimpleNamespace(monotonic=lambda:next(times)))
    calls=[]
    with pytest.raises(ac.AcquisitionError,match='batch_time_budget'): run(runner,tmp_path,(FIRST,),calls)
    assert not calls and read(tmp_path)['windows'][FIRST]['state']=='pending'
