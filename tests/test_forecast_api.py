import json
from fastapi.testclient import TestClient
import pytest
from forecast_api.main import app, create_app, MAX_BODY_BYTES
from test_grid_demand_serving import payload


def test_health_and_ready():
    with TestClient(app) as c:
        assert c.get('/health').json()=={'status':'ok'}
        assert c.get('/ready').json()=={'status':'ready','model_id':'synthetic_weekly_naive_v1','execution_mode':'synthetic'}
        r=c.post('/v1/forecast',json=payload())
        assert r.status_code==200
        assert len(r.json()['forecasts'])==24
        assert r.json()['forecasts'][-1]['predicted_mwh']==16824


def test_unavailable():
    with TestClient(create_app(None)) as c:
        assert c.get('/health').status_code==200
        assert c.get('/ready').status_code==503
        assert c.post('/v1/forecast',json=payload()).status_code==503


@pytest.mark.parametrize('body',[b'{',b'{"a":1,"a":2}',b'{"nested":{"a":1,"a":2}}',b'{"a":NaN}',b'{"a":Infinity}',b'\xff',b'['*1200+b']'*1200])
def test_bad_json(body):
    with TestClient(app) as c:
        r=c.post('/v1/forecast',content=body,headers={'content-type':'application/json'})
        assert r.status_code==400 and r.json()['error']['code']=='INVALID_JSON'


def test_oversized_content_length():
    with TestClient(app) as c:
        r=c.post('/v1/forecast',content=b' '* (MAX_BODY_BYTES+1),headers={'content-type':'application/json'})
        assert r.status_code==413


def test_oversized_stream():
    with TestClient(app) as c:
        r=c.post('/v1/forecast',content=iter([b' '*8192,b' '*8192,b' ']),headers={'content-type':'application/json'})
        assert r.status_code==413


def test_wrong_media_type():
    with TestClient(app) as c:
        assert c.post('/v1/forecast',content='{}').status_code==400


def test_invalid_length():
    with TestClient(app) as c:
        r=c.post('/v1/forecast',content=b'{}',headers={'content-type':'application/json','content-length':'1'})
        assert r.status_code==400


def test_validation_error_no_input_leak():
    p=payload(); p['secret_field']='SECRET_DO_NOT_ECHO'
    with TestClient(app) as c:
        r=c.post('/v1/forecast',json=p)
        assert r.status_code==422 and r.json()['error']['code']=='INVALID_REQUEST_FIELDS'
        assert 'SECRET_DO_NOT_ECHO' not in r.text and 'secret_field' not in r.text


def test_overflow_number():
    p=payload(); p['observations'][0]['demand_mwh']=123456
    raw=json.dumps(p).replace('123456','1e999')
    with TestClient(app) as c:
        assert c.post('/v1/forecast',content=raw,headers={'content-type':'application/json'}).status_code==422


@pytest.mark.parametrize('raises',[False,True])
def test_internal_error_sanitized(raises,caplog):
    class Bad:
        def predict(self,matrix):
            if raises: raise RuntimeError('SECRET_DO_NOT_ECHO')
            return [float('nan')]*24
    with TestClient(create_app(Bad())) as c:
        r=c.post('/v1/forecast',json=payload())
        assert r.status_code==500 and r.json()['error']['code']=='PREDICTION_FAILURE'
        assert 'SECRET_DO_NOT_ECHO' not in r.text and 'SECRET_DO_NOT_ECHO' not in caplog.text


def test_openapi_contract():
    with TestClient(app) as c:
        s=c.get('/openapi.json').json()['paths']['/v1/forecast']['post']
        request=s['requestBody']['content']['application/json']['schema']
        assert request['additionalProperties'] is False
        assert request['properties']['observations']['minItems']==48
        assert {'200','400','413','422','500','503'}<=set(s['responses'])


def test_json_depth_ignores_escaped_string_content():
    from forecast_api.main import check_json_depth
    check_json_depth(json.dumps({"note": '"' + '['*100 + '\\' + ']'*100}))
    with pytest.raises(ValueError): check_json_depth('['*9 + ']'*9)
