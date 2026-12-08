from datetime import datetime, timedelta, timezone
from dataclasses import FrozenInstanceError
import json
from hashlib import sha256
import pytest

from grid_demand.eia_source import ExtractionWindow, SuppliedPage, adapt_pages
from grid_demand.provenance import build_snapshot_candidate, canonical_bytes

START = datetime(2025,7,15,12,tzinfo=timezone.utc)
EXTRACTED = datetime(2026,11,21,20,0,1,tzinfo=timezone.utc)
ID = 'b8d514de-1127-49e9-9e17-02959328c4dc'


def row(value='123', hour=START):
    return {'period':hour.isoformat()[:13], 'value':value, 'respondent':'PJM',
            'type':'D', 'value-units':'megawatthours', 'respondent-name':'PJM synthetic'}


def candidate(rows, hours=1, **kw):
    adapted = adapt_pages(ExtractionWindow(START, START+timedelta(hours=hours)),
                          [SuppliedPage(0,168,{'response':{'data': rows,'total':len(rows)},
                             'request':{'api_key':'SYNTHETIC-SECRET'},'apiVersion':'2.1.0'})])
    return build_snapshot_candidate(adapted, extraction_id=kw.get('id',ID),
                                    extracted_at_utc=kw.get('time',EXTRACTED))


def test_manifest_integrity_and_metadata():
    c = candidate([row()]); m = json.loads(c.manifest_json)
    assert m['raw_sha256'] == sha256(c.raw_records_json).hexdigest()
    assert m['canonical_sha256'] == sha256(c.canonical_records_json).hexdigest()
    assert m['extraction_status']=='complete' and m['quality_status']=='candidate'
    assert m['evidence_kind']=='synthetic_supplied_response'
    assert m['api_version']=='2.1.0' and m['reported_total']==m['received_count']==1
    assert m['extracted_at_utc']=='2026-11-21T20:00:01Z'
    assert m['window_end_exclusive_utc']=='2025-07-15T13:00:00Z'
    assert m['request_parameters']['end']=='2025-07-15T12'
    assert m['point_in_time_availability_established'] is False
    assert m['source_transactional_consistency_established'] is False
    assert json.loads(c.raw_records_json)[0]['respondent-name']=='PJM synthetic'


def test_request_echo_not_retained():
    c=candidate([row()]); all_bytes=c.raw_records_json+c.canonical_records_json+c.manifest_json
    assert b'SYNTHETIC-SECRET' not in all_bytes and b'api_key' not in all_bytes


def test_deterministic_snapshot_and_timestamp_independent_data_hash():
    a=candidate([row()]); b=candidate([row()]); assert a==b
    c=candidate([row()],time=EXTRACTED+timedelta(days=1))
    assert a.raw_records_json==c.raw_records_json and a.canonical_records_json==c.canonical_records_json
    assert a.manifest_json!=c.manifest_json


def test_revision_changes_both_data_hashes():
    a=json.loads(candidate([row('123')]).manifest_json)
    b=json.loads(candidate([row('124')]).manifest_json)
    assert a['raw_sha256']!=b['raw_sha256'] and a['canonical_sha256']!=b['canonical_sha256']


def test_canonical_sort_key_order_and_duplicate_multiplicity():
    a={'period_utc':START,'demand_mwh':1}; b={'period_utc':START+timedelta(hours=1),'demand_mwh':2}
    assert canonical_bytes((a,b))==canonical_bytes((b,dict(reversed(list(a.items())))))
    assert canonical_bytes((a,a,b))!=canonical_bytes((a,b))


@pytest.mark.parametrize('a,b', [(None,'null'),(True,1),(1,1.0),('nan',float('nan')),
    (float('inf'),['float','+inf']), (START,'2025-07-15T12:00:00Z')])
def test_type_distinction(a,b):
    assert canonical_bytes((a,))!=canonical_bytes((b,))


@pytest.mark.parametrize('rows,hours,status,field,count', [([row(None)],1,'candidate','null_hours',1),
    ([],1,'rejected','missing_hours',1),([row(),row()],1,'rejected','duplicate_hours',1),
    ([row('NaN')],1,'rejected','invalid_hours',1),([row('bad')],1,'rejected','invalid_hours',1),
    ([False],1,'rejected','missing_hours',1)])
def test_quality_status(rows,hours,status,field,count):
    c=candidate(rows,hours); m=json.loads(c.manifest_json)
    assert m['extraction_status']=='complete' and m['quality_status']==status
    assert m['quality_counts'][field]==count
    assert json.loads(c.raw_records_json)==rows


@pytest.mark.parametrize('id',['../path','bad',ID.upper(),None])
def test_invalid_identity(id):
    with pytest.raises(ValueError): candidate([row()],id=id)


def test_naive_time_rejected():
    with pytest.raises(ValueError): candidate([row()],time=EXTRACTED.replace(tzinfo=None))


def test_artifacts_immutable():
    c=candidate([row()])
    with pytest.raises(FrozenInstanceError): c.raw_records_json=b'changed'
