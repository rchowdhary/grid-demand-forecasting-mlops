"""Independent synthetic cases plus actual native-contract tests."""
from datetime import datetime, timedelta, timezone
from copy import deepcopy
import json
import math
import pytest
from grid_demand.data_quality_monitoring import inspect_input_quality
from grid_demand.forecast_output_monitoring import inspect_forecast_output
from grid_demand.distribution_monitoring import summarize_distribution, compare_distributions
from grid_demand.performance_monitoring import calculate_forecast_performance

T=datetime(2024,3,1,tzinfo=timezone.utc)
def stamp(dt):return dt.strftime('%Y-%m-%dT%H:%M:%SZ')
def request():
    return {'origin_utc':stamp(T),'observations':[{'period_utc':stamp(T+timedelta(hours=h-lag)), 'demand_mwh':100+h} for lag in (48,168) for h in range(1,25)]}
def forecast():
    return {'schema_version':'v1','region':'PJM','measurement_type':'D','unit':'MWh','origin_utc':stamp(T),'source_cutoff_utc':stamp(T-timedelta(hours=24)), 'model_id':'synthetic_weekly_naive_v1','execution_mode':'synthetic','forecasts':[{'horizon':h,'target_period_utc':stamp(T+timedelta(hours=h)),'predicted_mwh':100+h} for h in range(1,25)]}
def serial(r):
    return json.dumps(r,allow_nan=False,sort_keys=True)

def test_valid_request_order_independent():
    a=request();r=inspect_input_quality(a)
    assert r['origin_eligible'] and r['valid_feature_coverage']==1 and r['latest_valid_required_age_hours']==24
    assert r['latest_valid_required_cutoff_gap_hours']==0
    a['observations'].reverse(); assert r==inspect_input_quality(a)
    assert r['input_provenance']=='UNVERIFIED';serial(r)

def test_input_missing_and_duplicate():
    a=request(); a['observations'][0]=deepcopy(a['observations'][1]);r=inspect_input_quality(a)
    assert r['supplied_rows']==48 and r['missing_required_identities']==1 and r['duplicate_identities']==1
    assert r['valid_required_identities']==46 and r['invalid_required_identities']==1 and not r['origin_eligible']

@pytest.mark.parametrize('v',[None,False,True,0,-1,math.nan,math.inf,-math.inf,'100',10**400])
def test_input_bad_measurement(v):
    a=request();a['observations'][0]['demand_mwh']=v;r=inspect_input_quality(a)
    assert r['invalid_measurement_rows']==1 and r['invalid_required_identities']==1 and r['missing_required_identities']==0 and not r['origin_eligible'];serial(r)

@pytest.mark.parametrize('value',['2024-03-01T00:00:00+00:00','2024-02-30T00:00:00Z','2024-03-01T01:00:00Z','0001-01-01T00:00:00Z','9999-12-31T00:00:00Z',None])
def test_invalid_origin(value):
    a=request();a['origin_utc']=value;assert inspect_input_quality(a)['diagnostic_codes']==['INVALID_ORIGIN']

def test_after_cutoff_and_unexpected():
    a=request();a['observations'][0]['period_utc']=stamp(T-timedelta(hours=23));r=inspect_input_quality(a)
    assert r['after_cutoff_rows']==r['unexpected_rows']==r['missing_required_identities']==1

def test_input_bad_shape_and_bound():
    assert inspect_input_quality({'secret-marker':1})['status']=='INVALID'
    a=request();a['observations']=[{}]*257;assert inspect_input_quality(a)['supplied_rows'] is None
    a=request();a['observations'][0]={'secret-marker':5};r=inspect_input_quality(a)
    assert r['malformed_rows']==1 and 'secret-marker' not in serial(r)

def test_input_invalid_time_and_empty():
    a=request();a['observations'][0]['period_utc']='secret-marker';r=inspect_input_quality(a)
    assert r['invalid_timestamp_rows']==1 and r['missing_required_identities']==1 and 'secret-marker' not in serial(r)
    a['observations']=[];r=inspect_input_quality(a);assert r['valid_feature_coverage']==0 and r['latest_valid_required_age_hours'] is None

def test_valid_output_and_negative_prediction():
    a=forecast();a['forecasts'][0]['predicted_mwh']=-25;r=inspect_forecast_output(request(),a)
    assert r['status']=='VALID' and r['valid_horizon_coverage']==1;serial(r)

@pytest.mark.parametrize('mutation,code',[('missing','MISSING_HORIZON'),('duplicate','DUPLICATE_HORIZON'),('order','INVALID_HORIZON_ORDER'),('target','TARGET_MISALIGNED'),('horizon','INVALID_HORIZON'),('metadata','INVALID_FORECAST_METADATA'),('cutoff','INVALID_FORECAST_METADATA'),('origin','INVALID_FORECAST_METADATA'),('extra','INVALID_FORECAST_FIELDS'),('malformed','INVALID_FORECAST_ROW')])
def test_output_mutations(mutation,code):
    a=forecast();fs=a['forecasts']
    if mutation=='missing':fs.pop()
    elif mutation=='duplicate':fs.append(deepcopy(fs[0]))
    elif mutation=='order':fs.reverse()
    elif mutation=='target':fs[0]['target_period_utc']=fs[1]['target_period_utc']
    elif mutation=='horizon':fs[0]['horizon']=True
    elif mutation=='metadata':a['model_id']='secret-marker'
    elif mutation=='cutoff':a['source_cutoff_utc']=a['origin_utc']
    elif mutation=='origin':a['origin_utc']='secret-marker'
    elif mutation=='extra':a['extra']=0
    else:fs[0]={}
    r=inspect_forecast_output(request(),a);assert r['status']=='INVALID' and code in r['diagnostic_codes'];assert 'secret-marker' not in serial(r)
    if mutation=='duplicate':assert r['horizon_completeness']==1 and r['valid_horizon_coverage']==23/24

@pytest.mark.parametrize('v',[True,None,'123',math.nan,math.inf,10**400])
def test_output_invalid_number(v):
    a=forecast();a['forecasts'][0]['predicted_mwh']=v;r=inspect_forecast_output(request(),a)
    assert r['invalid_prediction_rows']==1 and r['valid_horizons']==23;serial(r)

def test_output_invalid_reference():
    assert inspect_forecast_output({},forecast())['diagnostic_codes']==['INVALID_REFERENCE_REQUEST']


def meta(**kw):
    return dict(region='PJM',unit='MWh',measurement_type='D',feature='demand_mwh',frequency='hourly',hour_of_day=None,season='ALL',window_start_utc='2024-01-01T00:00:00Z',window_end_utc='2024-01-02T00:00:00Z')|kw

def test_distribution_known_quantiles():
    r=summarize_distribution([4,1,3,2],meta());s=r['statistics']
    assert s==pytest.approx(dict(mean=2.5,population_stddev=math.sqrt(1.25),minimum=1,q25=1.75,median=2.5,q75=3.25,maximum=4))
    assert r==summarize_distribution([1,2,3,4],meta());serial(r)

def test_distribution_comparison():
    a=summarize_distribution([1,2,3],meta());b=summarize_distribution([2,3,4],meta(window_start_utc='2024-01-02T00:00:00Z',window_end_utc='2024-01-03T00:00:00Z'))
    r=compare_distributions(a,b);assert r['changes']['mean']==1 and r['relative_mean_change']==.5 and r['changes']['population_stddev']==0
    assert all(v==0 for v in compare_distributions(a,a)['changes'].values());serial(r)

def test_distribution_empty_constant_and_zero_reference():
    a=summarize_distribution([],meta());b=summarize_distribution([4],meta());r=compare_distributions(a,b)
    assert r['status']=='UNAVAILABLE' and all(v is None for v in r['changes'].values()) and r['relative_mean_change'] is None
    assert b['statistics']['population_stddev']==0
    c=summarize_distribution([-1,1],meta(feature='predicted_mwh'));d=summarize_distribution([2,2],meta(feature='predicted_mwh'))
    assert compare_distributions(c,d)['relative_mean_change'] is None;serial(r)

@pytest.mark.parametrize('kw',[dict(unit='MW'),dict(region='other'),dict(frequency='daily'),dict(feature='secret-marker'),dict(hour_of_day=True),dict(season='secret-marker'),dict(window_end_utc='2023-01-01T00:00:00Z')])
def test_distribution_invalid_metadata(kw):
    with pytest.raises(ValueError,match='INVALID_DISTRIBUTION'):summarize_distribution([1],meta(**kw))

@pytest.mark.parametrize('v',[True,math.nan,math.inf,None,0,-1,'secret-marker',10**400])
def test_distribution_invalid_values(v):
    with pytest.raises(ValueError,match='INVALID_DISTRIBUTION_VALUE'):summarize_distribution([v],meta())

@pytest.mark.parametrize('kw',[dict(feature='lag_48_mwh'),dict(hour_of_day=1),dict(season='DJF')])
def test_distribution_incompatible(kw):
    with pytest.raises(ValueError,match='INCOMPATIBLE'):compare_distributions(summarize_distribution([1],meta()),summarize_distribution([1],meta(**kw)))

def test_distribution_tampered_summary():
    a=summarize_distribution([1,2,3],meta());b=deepcopy(a);b['statistics']['median']=100
    with pytest.raises(ValueError,match='INVALID_DISTRIBUTION_SUMMARY'):compare_distributions(a,b)

def test_distribution_overflow():
    a=summarize_distribution([-1e308],meta(feature='predicted_mwh'));b=summarize_distribution([1e308],meta(feature='predicted_mwh'))
    with pytest.raises(ValueError,match='NUMERICAL_RANGE_EXCEEDED'):compare_distributions(a,b)

MODEL='synthetic_fixture_v1'
def identity(h,origin=T):return dict(forecast_partition='synthetic',origin_utc=stamp(origin),horizon=h,target_period_utc=stamp(origin+timedelta(hours=h)))
def elig(h,state='SCORABLE',origin=T):return identity(h,origin)|{'eligibility':state}
def pred(h,v,origin=T):return identity(h,origin)|{'model_id':MODEL,'predicted_mwh':v}
def target(h,v,origin=T):return {'forecast_partition':'synthetic','target_period_utc':identity(h,origin)['target_period_utc'],'target_mwh':v}
def perf(p,t,e):return calculate_forecast_performance(p,t,e,model_id=MODEL)

def test_performance_known_example():
    p=[pred(i+1,v) for i,v in enumerate([110,115,150,140])];t=[target(i+1,v) for i,v in enumerate([100,120,140,160])];e=[elig(h) for h in range(1,5)]
    r=perf(p,t,e);assert r['overall']['metrics']==pytest.approx(dict(scored_count=4,mae_mwh=11.25,rmse_mwh=12.5,mean_error_mwh=-1.25))
    assert r==perf(p[::-1],t[::-1],e[::-1]);assert r['by_horizon'][4]['metrics']['mae_mwh'] is None;serial(r)

def test_performance_unequal_horizon_groups():
    d=T+timedelta(days=1);p=[pred(1,100),pred(2,120),pred(1,110,d)];t=[target(1,100),target(2,100),target(1,100,d)];e=[elig(1),elig(2),elig(1,origin=d)]
    r=perf(p,t,e);assert r['overall']['metrics']['rmse_mwh']==pytest.approx(math.sqrt(500/3))
    assert r['by_horizon'][0]['metrics']['scored_count']==2 and r['by_horizon'][1]['metrics']['scored_count']==1

def test_performance_coverage_and_exclusive_dispositions():
    e=[elig(1),elig(2),elig(3),elig(4),elig(5),elig(6,'OUTSIDE_BOUNDARY'),elig(7,'TARGET_UNAVAILABLE'),elig(8,'FEATURE_INELIGIBLE')]
    p=[pred(1,100),pred(3,math.nan),pred(4,100),pred(5,100),pred(6,100),pred(7,100)]
    t=[target(1,100),target(2,100),target(3,100),target(5,None)]
    r=perf(p,t,e);o=r['overall'];c=o['counts']
    assert (c['scheduled'],c['authorized'],c['potentially_scorable'],c['valid_predictions'],c['scored'])==(8,7,5,5,1)
    assert o['issuance_coverage']==5/7 and o['scoring_coverage']==1/5 and c['unscored_authorized']==6
    for k in ('feature_ineligible','outside_boundary','target_unavailable_by_policy','missing_target','invalid_target','scorable_missing_prediction','scorable_invalid_prediction'):assert c[k]==1
    assert r['status']=='INCOMPLETE';serial(r)

def test_performance_boundary_complete_issuance():
    r=perf([pred(1,100),pred(2,120)],[target(1,100)],[elig(1),elig(2,'OUTSIDE_BOUNDARY')]);assert r['status']=='VALID' and r['overall']['issuance_coverage']==r['overall']['scoring_coverage']==1

def test_performance_empty():
    r=perf([],[],[]);assert r['status']=='UNAVAILABLE' and r['overall']['issuance_coverage'] is None and r['overall']['scoring_coverage'] is None;serial(r)

@pytest.mark.parametrize('kind,code',[('elig','DUPLICATE_ELIGIBILITY'),('pred','DUPLICATE_PREDICTION'),('target','DUPLICATE_TARGET'),('wrong_target','TARGET_MISALIGNED'),('unknown_pred','UNAUTHORIZED_PREDICTION'),('unknown_target','UNAUTHORIZED_TARGET'),('feature','UNAUTHORIZED_PREDICTION'),('wrong_model','INVALID_PREDICTION_RECORD'),('partition','INVALID_FORECAST_IDENTITY'),('protected','PROTECTED_PERIOD')])
def test_performance_rejections(kind,code):
    p=[pred(1,100)];t=[target(1,100)];e=[elig(1)]
    if kind=='elig':e*=2
    elif kind=='pred':p*=2
    elif kind=='target':t*=2
    elif kind=='wrong_target':p[0]['target_period_utc']=identity(2)['target_period_utc']
    elif kind=='unknown_pred':p.append(pred(2,100))
    elif kind=='unknown_target':t.append(target(2,100))
    elif kind=='feature':e[0]['eligibility']='FEATURE_INELIGIBLE'
    elif kind=='wrong_model':p[0]['model_id']='synthetic_fixture_v2'
    elif kind=='partition':e[0]['forecast_partition']='heldout'
    else:e=[elig(1,origin=datetime(2025,1,1,tzinfo=timezone.utc))]
    with pytest.raises(ValueError,match=code):perf(p,t,e)

def test_performance_large_finite_and_overflow():
    r=perf([pred(1,1e308)],[target(1,1)],[elig(1)]);assert r['overall']['metrics']['rmse_mwh']==1e308;serial(r)
    with pytest.raises(ValueError,match='NUMERICAL_RANGE_EXCEEDED'):perf([pred(1,-1e308)],[target(1,1e308)],[elig(1)])

def test_native_contract_input_and_output():
    from grid_demand.pipeline_fixture import make_request
    from grid_demand.serving_features import prepare_features
    from grid_demand.serving_predictor import forecast as native_forecast, SyntheticWeeklyNaive
    from grid_demand.pipeline_verification import verify
    a=make_request();prepare_features(a);b=native_forecast(a,SyntheticWeeklyNaive());verify(a,b)
    assert inspect_input_quality(a)['origin_eligible']
    assert inspect_forecast_output(a,b)['status']=='VALID'
    a['observations'].reverse();prepare_features(a);assert inspect_input_quality(a)['origin_eligible']

def test_native_contract_rejected_inputs():
    from grid_demand.pipeline_fixture import make_request
    from grid_demand.serving_features import prepare_features
    from grid_demand.serving_contract import RequestError
    for mode in ('missing','duplicate','invalid','unexpected'):
        a=make_request();obs=a['observations']
        if mode=='missing':obs.pop()
        elif mode=='duplicate':obs[0]=deepcopy(obs[1])
        elif mode=='invalid':obs[0]['demand_mwh']=False
        else:obs[0]['period_utc']=a['origin_utc']
        with pytest.raises(RequestError):prepare_features(a)
        assert not inspect_input_quality(a)['origin_eligible']


def test_present_timestamp_missing_measurement():
    a=request();del a['observations'][0]['demand_mwh'];r=inspect_input_quality(a)
    assert r['present_required_identities']==48 and r['missing_required_identities']==0
    assert r['invalid_required_identities']==1 and r['malformed_rows']==1 and not r['origin_eligible']


def test_present_horizon_missing_prediction():
    a=forecast();del a['forecasts'][0]['predicted_mwh'];r=inspect_forecast_output(request(),a)
    assert r['present_horizons']==24 and r['missing_horizons']==0 and r['valid_horizons']==23
    assert r['malformed_rows']==1 and r['status']=='INVALID'


def test_bounds_and_unverified_metadata():
    with pytest.raises(ValueError,match='INVALID_DISTRIBUTION_COLLECTION'):
        summarize_distribution([1]*100001,meta())
    with pytest.raises(ValueError,match='INVALID_PERFORMANCE_COLLECTION'):
        perf([],[],[{}]*100001)
    with pytest.raises(ValueError,match='UNSUPPORTED_DEVELOPMENT_PREDICTOR'):
        calculate_forecast_performance([],[],[],model_id='M2')
    with pytest.raises(ValueError,match='INVALID_DISTRIBUTION_METADATA'):
        summarize_distribution([1],meta(provenance='SYNTHETIC_FIXTURE'))


def test_performance_other_model_is_separate():
    p=[pred(1,110)];p[0]['model_id']='synthetic_fixture_v2'
    r=calculate_forecast_performance(p,[target(1,100)],[elig(1)],model_id='synthetic_fixture_v2')
    assert r['model_id']=='synthetic_fixture_v2' and r['overall']['metrics']['mae_mwh']==10
    assert r['input_provenance']=='UNVERIFIED'


def test_performance_cross_year_boundary_rejected():
    with pytest.raises(ValueError,match='PROTECTED_PERIOD'):
        perf([],[],[elig(24,origin=datetime(2024,12,31,tzinfo=timezone.utc))])


def test_distribution_relative_overflow():
    a=summarize_distribution([1e-308],meta());b=summarize_distribution([1e308],meta())
    with pytest.raises(ValueError,match='NUMERICAL_RANGE_EXCEEDED'):compare_distributions(a,b)
