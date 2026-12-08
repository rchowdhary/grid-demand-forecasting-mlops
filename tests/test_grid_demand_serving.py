from datetime import datetime, timedelta, timezone
from math import sin, cos, pi
import copy
import pytest

from grid_demand.serving_contract import RequestError
from grid_demand.serving_features import prepare_features
from grid_demand.serving_predictor import forecast, SyntheticWeeklyNaive, PredictionError


def payload(origin=datetime(2026, 2, 28, tzinfo=timezone.utc)):
    def stamp(t): return t.isoformat().replace("+00:00", "Z")
    return {"origin_utc": stamp(origin), "observations": [
        {"period_utc": stamp(origin + timedelta(hours=h-lag)), "demand_mwh": lag*100 + h}
        for lag in (168, 48) for h in range(1,25)
    ]}


def test_exact_vectors_and_rollover():
    origin = datetime(2026, 2, 28, tzinfo=timezone.utc)
    raw = payload(origin)
    before = copy.deepcopy(raw)
    features = prepare_features(raw)
    assert raw == before
    assert features.source_cutoff_utc == origin - timedelta(hours=24)
    assert len(features.matrix) == 24
    for h, vector in enumerate(features.matrix, 1):
        target = origin + timedelta(hours=h)
        assert features.targets[h-1] == target
        assert vector == pytest.approx((4800+h,16800+h,h,sin(2*pi*target.weekday()/7),cos(2*pi*target.weekday()/7),sin(2*pi*(target.month-1)/12),cos(2*pi*(target.month-1)/12)))
    assert features.targets[-1].month == 3


@pytest.mark.parametrize("origin", [datetime(2026,3,8,tzinfo=timezone.utc),datetime(2026,11,1,tzinfo=timezone.utc),datetime(2028,2,29,tzinfo=timezone.utc),datetime(2026,12,31,tzinfo=timezone.utc)])
def test_calendar_boundaries(origin):
    f = prepare_features(payload(origin))
    assert len(f.matrix)==24 and f.targets[-1]==origin+timedelta(days=1)
    t=f.targets[-1]
    assert f.matrix[-1][-2:] == pytest.approx((sin(2*pi*(t.month-1)/12),cos(2*pi*(t.month-1)/12)))


def test_order_independence():
    p = payload(); expected = prepare_features(p); p['observations'].reverse()
    assert prepare_features(p) == expected


@pytest.mark.parametrize("value", [True, False, "12", None, 0, -1, float('nan'), float('inf'), 10**400])
def test_bad_demand(value):
    p=payload(); p['observations'][0]['demand_mwh']=value
    with pytest.raises(RequestError, match="positive finite"):
        prepare_features(p)


@pytest.mark.parametrize("value", ["2026-02-28T01:00:00Z", "2026-02-28T00:00:00+00:00", "2026-02-28T00:00:01Z", "2026-02-30T00:00:00Z", 123, "0001-01-01T00:00:00Z", "9999-12-31T00:00:00Z"])
def test_bad_origin(value):
    p=payload(); p['origin_utc']=value
    with pytest.raises(RequestError): prepare_features(p)


@pytest.mark.parametrize("kind,code", [
    ('missing','MISSING_REQUIRED_OBSERVATION'),('extra','UNEXPECTED_OBSERVATION'),
    ('duplicate','DUPLICATE_OBSERVATION'),('wrong_hour','UNEXPECTED_OBSERVATION'),
    ('after_cutoff','OBSERVATION_AFTER_CUTOFF'),('extra_key','INVALID_REQUEST_FIELDS'),
    ('target_field','INVALID_OBSERVATION_FIELDS'),('timestamp','INVALID_TIMESTAMP'),
    ('wrong_container','INVALID_OBSERVATIONS'),
])
def test_invalid_request_no_prediction(kind, code):
    p=payload(); rows=p['observations']
    if kind=='missing': rows.pop()
    if kind=='extra': rows.append(dict(rows[0]))
    if kind=='duplicate': rows[0]['period_utc']=rows[1]['period_utc']
    if kind=='wrong_hour': rows[0]['period_utc']='2026-02-01T00:00:00Z'
    if kind=='after_cutoff': rows[0]['period_utc']=p['origin_utc']
    if kind=='extra_key': p['model_path']='forbidden'
    if kind=='target_field': rows[0]['target_mwh']=1
    if kind=='timestamp': rows[0]['period_utc']='2026-02-01T00:01:00Z'
    if kind=='wrong_container': p['observations']={}
    class Never:
        def predict(self, matrix): pytest.fail('Predictor called for invalid input')
    with pytest.raises(RequestError) as e: forecast(p,Never())
    assert e.value.code==code


def test_synthetic_prediction():
    result=forecast(payload(), SyntheticWeeklyNaive())
    assert result['model_id']=='synthetic_weekly_naive_v1'
    assert result['execution_mode']=='synthetic'
    assert result['unit']=='MWh' and result['region']=='PJM' and result['measurement_type']=='D'
    assert [x['horizon'] for x in result['forecasts']]==list(range(1,25))
    assert [x['predicted_mwh'] for x in result['forecasts']]==list(range(16801,16825))
    assert result['forecasts'][-1]['target_period_utc']=='2026-03-01T00:00:00Z'


@pytest.mark.parametrize('values', [[],[1]*23,[1]*25,[float('nan')]*24,[float('inf')]*24,[True]*24,['2']*24,[[1]]*24,None,'1'*24,[10**400]*24])
def test_invalid_predictor_output(values):
    class Bad:
        def predict(self,matrix): return values
    with pytest.raises(PredictionError): forecast(payload(), Bad())


def test_finite_predictions_not_clipped():
    class Raw:
        def predict(self,matrix): return [-1.0]*24
    assert forecast(payload(),Raw())['forecasts'][0]['predicted_mwh']==-1.0
