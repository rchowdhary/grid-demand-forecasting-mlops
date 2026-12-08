"""Network-isolated acquisition, rejected window disposition and continuation."""
from datetime import datetime, timedelta, timezone
import json
import httpx
import pytest

from grid_demand import historical_acquisition as ac, historical_disposition as hd
from grid_demand.eligibility import assess_forecast_origin
from grid_demand.forecast_contract import build_forecast_plan
from grid_demand.eia_source import map_record
from grid_demand.validation import validate_hourly_window
from test_grid_demand_historical_acquisition import runner, run, FIRST, SECOND, read, KEY
from test_grid_demand_eia_http import no_network
from test_grid_demand_historical_disposition import write_report, approve, KIND


def test_continue_without_reacquiring_and_original_state(runner,tmp_path):
    root=tmp_path/'store'; root.mkdir(); calls=[]
    with pytest.raises(ac.AcquisitionError): run(runner,root,(FIRST,SECOND),calls,missing=True,null=True)
    write_report(root)
    with pytest.raises(ac.AcquisitionError): run(runner,root,(SECOND,),calls)
    approve(root)
    out=run(runner,root,(FIRST,SECOND),calls)
    assert out['requested_windows']==(SECOND,) and out['completed_windows']==(SECOND,) and len(calls)==2
    assert read(root)['windows'][FIRST]['state']=='rejected'
    # Removing the disposition cannot permit continuation or reacquisition.
    (root/'dispositions'/f'{FIRST}.json').unlink()
    with pytest.raises(ac.AcquisitionError): run(runner,root,(FIRST,),calls)
    assert len(calls)==2


@pytest.mark.parametrize('problem',['invalid','duplicate','outside','empty','all_null','metadata'])
def test_unsupported_quality_refused(runner,tmp_path,problem):
    root=tmp_path/'store'; root.mkdir()
    def handler(req):
        start=datetime.fromisoformat(req.url.params['start']).replace(tzinfo=timezone.utc)
        rows=[{'period':(start+timedelta(hours=i)).strftime('%Y-%m-%dT%H'),'respondent':'PJM','type':'D','value-units':'megawatthours','value':'1000'} for i in range(167)]
        if problem=='invalid': rows[0]['value']='bad'
        if problem=='duplicate': rows.insert(0,dict(rows[0]))
        if problem=='outside': rows.append(dict(rows[-1],period=(start+timedelta(hours=168)).strftime('%Y-%m-%dT%H')))
        if problem=='empty': rows=[]
        if problem=='all_null':
            for row in rows: row['value']=None
        if problem=='metadata': rows[0]['respondent']='WRONG'
        return httpx.Response(200,json={'apiVersion':'2.1','response':{'total':len(rows),'data':rows}})
    with pytest.raises(ac.AcquisitionError,match='quality_rejected'):
        runner[0].run(ac.acquire_mocked_batch(root,(FIRST,),api_key=KEY,transport=httpx.MockTransport(handler)))
    write_report(root)
    with pytest.raises(hd.DispositionError,match='ineligible_quality'): hd.prepare(root,FIRST,1,kind=KIND)
    assert not (root/'dispositions').exists()


def test_forecast_eligibility_distinct_missing_and_null(runner,tmp_path):
    root=tmp_path/'store'; root.mkdir()
    # First warmup week: first label NULL; last expected label absent.
    with pytest.raises(ac.AcquisitionError): run(runner,root,(FIRST,),[],missing=True,null=True)
    write_report(root); approve(root)
    entry=read(root)['windows'][FIRST]; candidate=ac.read_snapshot(root,entry['snapshot_id']); w=ac.WINDOWS[FIRST]
    q=validate_hourly_window(tuple(map_record(row) for row in json.loads(candidate.raw_records_json)),start_utc=w.start_utc,end_utc=w.end_exclusive_utc-timedelta(hours=1))
    assert q.null_hours==(w.start_utc,) and q.missing_hours==(w.end_exclusive_utc-timedelta(hours=1),)
    plan=build_forecast_plan(datetime(2021,12,14,tzinfo=timezone.utc))
    # 168-hour lag includes Dec 7 23:00; no substitution.
    out=assess_forecast_origin(plan,feature_report=q,target_report=q)
    assert not out.issuance_eligible and any(e.reason=='missing_timestamp' for e in out.feature_exclusions)
    assert not out.potentially_scorable_target_hours
