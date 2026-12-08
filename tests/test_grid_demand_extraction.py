import json
from dataclasses import replace

import httpx
import pytest

from grid_demand.eia_http import ExtractionError, HttpPolicy
from grid_demand.eia_source import json_bytes
from grid_demand.provenance import HTTP_MANIFEST_VERSION
from grid_demand.snapshot_store import persist_snapshot, read_snapshot, SnapshotError
from test_grid_demand_eia_http import run, row, response, Clock, no_network


def test_mocked_pagination_roundtrip(run, tmp_path):
    seen=[]
    c=Clock()
    def handler(req):
        n=int(req.url.params['offset'])
        seen.append((n,c.t))
        return response([row(n)],total='2')
    candidate=run(handler,policy=HttpPolicy(page_size=1),clock=c)
    m=json.loads(candidate.manifest_json)
    assert seen==[(0,0),(1,1)]
    assert m['manifest_format']==HTTP_MANIFEST_VERSION
    assert m['evidence_kind']=='mocked_http_response'
    assert m['quality_status']=='candidate'
    assert m['point_in_time_availability_established'] is False
    assert m['source_transactional_consistency_established'] is False
    assert m['retrieval_receipt']['pages'][1]['offset']==1
    identity=persist_snapshot(tmp_path,candidate)
    assert read_snapshot(tmp_path,identity)==candidate


@pytest.mark.parametrize('rows,quality', [([], 'rejected'), ([row(),row()], 'rejected'), ([row(value=None),row(1)],'candidate')])
def test_complete_quality_separated(run, tmp_path,rows,quality):
    candidate=run(lambda r: response(rows))
    m=json.loads(candidate.manifest_json)
    assert m['quality_status']==quality and m['extraction_status']=='complete'
    assert read_snapshot(tmp_path,persist_snapshot(tmp_path,candidate))==candidate


@pytest.mark.parametrize('kind', ['changed_total','empty','too_many','over_limit','page_limit','unsorted','error','bad_version'])
def test_incomplete_or_unsafe_rejected(run, kind):
    def handler(req):
        offset=int(req.url.params['offset'])
        if kind=='changed_total': return response([row(offset)],total=2 if not offset else 3)
        if kind=='empty': return response([],total=2)
        if kind=='too_many': return response([row(),row(1)],total=1)
        if kind=='over_limit': return response([],total=2049)
        if kind=='page_limit': return response([row()],total=2)
        if kind=='unsorted': return response([row(1-offset)],total=2)
        if kind=='error': return response(error='bad')
        return response([row(offset)],total=2,apiVersion='2.1' if not offset else '2.2')
    with pytest.raises(ExtractionError):
        run(handler,policy=HttpPolicy(page_size=1,page_limit=1 if kind=='page_limit' else 16))


@pytest.mark.parametrize('kind',['version','evidence','offset','count','status','attempts','hash','time','endpoint','extra','bytes','point_in_time'])
def test_receipt_tampering_rejected(run, tmp_path,kind):
    c=run(lambda r:response())
    m=json.loads(c.manifest_json)
    receipt=m['retrieval_receipt']; page=receipt['pages'][0]
    if kind=='version': m['manifest_format']='future'
    elif kind=='evidence': m['evidence_kind']='live_http_retrieval'
    elif kind=='offset': page['offset']=1
    elif kind=='count': page['received']=False
    elif kind=='status': page['status']=201
    elif kind=='attempts': page['attempts']=5
    elif kind=='hash': page['records_sha256']='0'*64
    elif kind=='time': receipt['started_at_utc']='2030-01-01T00:00:00Z'
    elif kind=='endpoint': receipt['endpoint']='https://elsewhere.invalid'
    elif kind=='extra': receipt['api_key']='secret'
    elif kind=='bytes': receipt['decoded_bytes_read']=0
    else: m['point_in_time_availability_established']=True
    changed=replace(c,manifest_json=json_bytes(m))
    with pytest.raises(SnapshotError): persist_snapshot(tmp_path,changed)
    assert not (tmp_path/'snapshots').exists()
