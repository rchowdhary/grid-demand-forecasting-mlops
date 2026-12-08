"""Synthetic-only candidate tests; native_contract tests require accepted WP-04 sources."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from forecast_api.monitored import MonitoredASGI
from grid_demand import operational_monitoring as om, pipeline_monitoring as pm

# Reuse the existing native test's approved output-root fixture, not a guessed path.
if Path(__file__).with_name("test_forecast_pipeline.py").is_file():
    from test_forecast_pipeline import root  # noqa: F401


def event(**kwargs):
    fields = dict(execution_id=om.new_id(), component="forecast_api", operation="forecast",
                  outcome="SUCCESS", duration_ns=10, http_status=200)
    fields.update(kwargs)
    return om.make_event(**fields)


@pytest.mark.parametrize("changes", [dict(duration_ns=-1), dict(duration_ns=True), dict(duration_ns=2**63),
    dict(http_status=500), dict(outcome="secret"), dict(error_category="secret"), dict(stage="P01"),
    dict(input_provenance="SYNTHETIC_FIXTURE"), dict(execution_id="secret"), dict(timestamp_utc="bad"),
    dict(component="unknown"), dict(operation="unknown"), dict(execution_mode="genuine")])
def test_event_validation(changes):
    with pytest.raises(ValueError, match="INVALID_MONITORING_EVENT"):
        event(**changes)


def test_event_immutable_and_serializable():
    e = event()
    with pytest.raises(AttributeError):
        e.outcome = "INCOMPLETE"
    c = om.Collector()
    c.record(e)
    assert json.loads(json.dumps(c.report(), allow_nan=False))["events"][0]["event_id"] == e.event_id


@pytest.mark.parametrize("capacity", [0, True, -1, 100001, 1.5])
def test_capacity_invalid(capacity):
    with pytest.raises(ValueError):
        om.Collector(capacity)


def test_exact_aggregation_and_empty():
    c = om.Collector()
    assert c.report()["operations"]["forecast"]["success_proportion"] is None
    c.record(event(duration_ns=10))
    c.record(event(duration_ns=30, outcome="CLIENT_REJECTED", http_status=422, error_category="HTTP_CLIENT"))
    c.record(event(duration_ns=None, outcome="INTERNAL_FAILURE", http_status=500, error_category="HTTP_INTERNAL"))
    c.record(event(operation="health", duration_ns=100))
    r = c.report()
    f = r["operations"]["forecast"]
    assert r["complete"] and f["count"] == 3
    assert f["outcomes"]["CLIENT_REJECTED"] == 1 and f["outcomes"]["INTERNAL_FAILURE"] == 1
    assert f["success_proportion"] == 1/3 and f["non_success_proportion"] == 2/3
    assert f["internal_failure_proportion"] == 1/3
    assert f["duration_ns"] == {"count": 2, "mean": 20, "max": 30}
    assert r["operations"]["health"]["count"] == 1


def test_bounded_concurrent_collection():
    c = om.Collector(20)
    rows = [event() for _ in range(100)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(c.record, rows)) == 20
    r = c.report()
    assert r["retained_event_count"] == 20 and r["dropped_event_count"] == 80 and not r["complete"]
    assert len({x["event_id"] for x in r["events"]}) == 20


def test_duplicates_and_snapshot_independence():
    c = om.Collector()
    e = event()
    assert c.record(e) and not c.record(e)
    r = c.report()
    assert r["collection_error_count"] == 1 and not r["complete"]
    r["events"][0]["outcome"] = "wrong"
    assert c.report()["events"][0]["outcome"] == "SUCCESS"


SCOPE = {"type": "http", "method": "POST", "path": "/v1/forecast", "headers": [(b"authorization", b"private-marker")], "query_string": b"private-marker"}


def invoke(app, scope=None, *, send_error=False):
    sent = []
    async def receive():
        return {"type": "http.request", "body": b"private-marker", "more_body": False}
    async def send(msg):
        if send_error:
            raise OSError("private-marker")
        sent.append(msg)
    asyncio.run(app(SCOPE.copy() if scope is None else scope, receive, send))
    return sent


@pytest.mark.parametrize("status,outcome", [(200,"SUCCESS"),(400,"CLIENT_REJECTED"),(413,"CLIENT_REJECTED"),
    (422,"CLIENT_REJECTED"),(503,"UNAVAILABLE"),(500,"INTERNAL_FAILURE"),(201,"OTHER_HTTP")])
def test_api_status_and_transparency(status, outcome):
    async def app(scope, receive, send):
        assert (await receive())["body"] == b"private-marker"
        await send({"type":"http.response.start","status":status,"headers": [(b"x",b"private-marker")]})
        await send({"type":"http.response.body","body":b"private-marker"})
    c = om.Collector()
    assert invoke(MonitoredASGI(app,c)) == invoke(app)
    r = c.report()
    assert len(r["events"]) == 1 and r["events"][0]["outcome"] == outcome
    assert r["events"][0]["http_status"] == status and r["events"][0]["duration_ns"] >= 0
    assert r["events"][0]["input_provenance"] == "UNVERIFIED"
    assert "private-marker" not in json.dumps(r)


@pytest.mark.parametrize("kind", ["start_only", "partial", "cancel", "exception", "send_error", "trailers_missing", "trailers_complete", "exception_after_body"])
def test_api_terminal_semantics(kind):
    async def app(scope, receive, send):
        await send({"type":"http.response.start","status":200,"trailers":kind.startswith("trailers")})
        if kind == "cancel":
            raise asyncio.CancelledError()
        if kind == "exception":
            raise RuntimeError("private-marker")
        if kind != "start_only":
            await send({"type":"http.response.body","body":b"private-marker","more_body":kind=="partial"})
        if kind == "trailers_complete":
            await send({"type":"http.response.trailers","headers":[]})
        if kind == "exception_after_body":
            raise RuntimeError("private-marker")
    c = om.Collector()
    wrapper = MonitoredASGI(app,c)
    if kind in {"cancel","exception","send_error","exception_after_body"}:
        with pytest.raises({"cancel":asyncio.CancelledError,"exception":RuntimeError,"send_error":OSError,"exception_after_body":RuntimeError}[kind]):
            invoke(wrapper, send_error=kind=="send_error")
    else:
        invoke(wrapper)
    row, = c.report()["events"]
    assert row["outcome"] == ("EXECUTION_FAILURE" if kind in {"exception","exception_after_body"} else "SUCCESS" if kind=="trailers_complete" else "INCOMPLETE")
    assert "private-marker" not in json.dumps(row)


def test_unmonitored_scopes_passthrough():
    async def app(scope, receive, send):
        await send({"type":"example"})
    c = om.Collector()
    for scope in ({"type":"lifespan"}, {"type":"http","method":"GET","path":"/private-marker"}):
        assert invoke(MonitoredASGI(app,c),scope) == invoke(app,scope)
    assert c.report()["retained_event_count"] == 0


def test_sink_failure_does_not_replace_response(monkeypatch):
    async def app(scope, receive, send):
        await send({"type":"http.response.start","status":200})
        await send({"type":"http.response.body"})
    c = om.Collector()
    def fail(*args):
        raise RuntimeError("private-marker")
    monkeypatch.setattr(c,"record",fail)
    assert invoke(MonitoredASGI(app,c)) == invoke(app)
    assert c.report()["collection_error_count"] == 1 and not c.report()["complete"]


class FakeRunFailed(Exception):
    def __init__(self, stage, run):
        super().__init__("private-marker")
        self.stage, self.run = stage, run


def stages(n=5):
    t = "2028-02-29T00:00:00.000000Z"
    return [dict(stage=s,status="SUCCEEDED",started_utc=t,ended_utc=t,duration_ns=i+1) for i,s in enumerate(om.STAGES[:n])]


def doubles(monkeypatch, tmp_path, mode):
    run = tmp_path / ("run-" + "a"*32)
    run.mkdir()
    marker = run / "manifest.json"
    marker.write_bytes(b"unchanged")
    calls = []
    def execute(config):
        calls.append(config)
        if mode == "pre":
            raise FakeRunFailed("P01",None)
        if mode in {"failure","missing","bad_failure"}:
            raise FakeRunFailed("P03",run)
        return run
    def verify(path):
        assert path == run
        if mode == "verify_fail":
            raise ValueError("private-marker")
        return {"run_id":run.name,"status":"SUCCEEDED","stages":stages(4 if mode=="bad_success" else 5)}
    def read(path):
        assert path == run / "failure.json"
        if mode == "missing":
            raise FileNotFoundError()
        return b"fixture"
    evidence = SimpleNamespace(check_run=verify,validate_root=lambda p:None,safe=lambda *a,**k:None,read=read,
        decode=lambda raw:dict(schema_version="v1",status="FAILED",run_id=run.name,failed_stage="P03",code="PIPELINE_STAGE_FAILED",
                               completed_stages=stages(1 if mode=="bad_failure" else 2),failed_utc="2028-02-29T00:00:00.000000Z"))
    monkeypatch.setattr(pm,"_dependencies",lambda:(execute,FakeRunFailed,evidence))
    return run, marker, calls


@pytest.mark.parametrize("mode", ["success","verify_fail","bad_success","failure","missing","bad_failure","pre"])
def test_pipeline_adapter_double(monkeypatch,tmp_path,mode):
    run,marker,calls = doubles(monkeypatch,tmp_path,mode)
    c = om.Collector()
    config = object()
    if mode in {"failure","missing","bad_failure","pre"}:
        with pytest.raises(FakeRunFailed) as err:
            pm.run_monitored_pipeline(config,c)
        assert err.value.stage == ("P01" if mode=="pre" else "P03")
    else:
        assert pm.run_monitored_pipeline(config,c) == run
    assert calls == [config] and marker.read_bytes() == b"unchanged" and set(run.iterdir()) == {marker}
    r = c.report()
    terminal = [x for x in r["events"] if x["operation"] == "pipeline"]
    assert len(terminal) == 1
    terminal = terminal[0]
    assert terminal["execution_id"] == run.name if mode != "pre" else not terminal["execution_id"].startswith("run-")
    assert terminal["stage"] == ("P01" if mode=="pre" else "P03" if mode in {"failure","missing","bad_failure"} else None)
    assert terminal["outcome"] == ("SUCCESS" if mode=="success" else "EVIDENCE_UNAVAILABLE" if mode in {"verify_fail","bad_success"} else "EXECUTION_FAILURE")
    assert terminal["input_provenance"] == ("UNVERIFIED" if mode in {"pre","verify_fail","bad_success"} else "SYNTHETIC_FIXTURE")
    assert r["complete"] == (mode not in {"verify_fail","bad_success","missing","bad_failure"})
    stage_rows = [x for x in r["events"] if x["operation"]=="stage"]
    assert len(stage_rows) == {"success":5,"failure":3,"missing":1,"bad_failure":1}.get(mode,0)
    if mode=="success":
        assert [x["duration_ns"] for x in stage_rows] == [1,2,3,4,5]
    assert "private-marker" not in json.dumps(r)


def test_pipeline_sink_failure(monkeypatch,tmp_path):
    run,_,_ = doubles(monkeypatch,tmp_path,"success")
    c = om.Collector()
    def fail(*args):
        raise ValueError("private-marker")
    monkeypatch.setattr(c,"record",fail)
    assert pm.run_monitored_pipeline(object(),c) == run
    assert c.report()["collection_error_count"] == 6 and not c.report()["complete"]


def test_native_contract_api():
    from fastapi.testclient import TestClient
    from forecast_api.main import app, create_app
    from forecast_api.monitored import create_monitored_app
    from grid_demand.pipeline_fixture import make_request
    c = om.Collector()
    with TestClient(app) as base, TestClient(create_monitored_app(c)) as observed:
        for route in ("/health","/ready"):
            expected, actual = base.get(route), observed.get(route)
            assert (expected.status_code,expected.content) == (actual.status_code,actual.content)
        for kwargs, status in [(dict(json=make_request()),200),(dict(json={}),422),
                               (dict(content=b"bad",headers={"content-type":"application/json"}),400),
                               (dict(content=b"x"*16385,headers={"content-type":"application/json"}),413)]:
            expected, actual = base.post("/v1/forecast",**kwargs), observed.post("/v1/forecast",**kwargs)
            assert expected.status_code == actual.status_code == status and expected.content == actual.content
    with TestClient(MonitoredASGI(create_app(None),c)) as unavailable:
        assert unavailable.post("/v1/forecast",json=make_request()).status_code == 503
    class Bad:
        def predict(self,matrix):
            raise RuntimeError("private-marker")
    with TestClient(MonitoredASGI(create_app(Bad()),c)) as failed:
        assert failed.post("/v1/forecast",json=make_request()).status_code == 500
    r = c.report()
    assert r["complete"] and r["retained_event_count"] == 8
    assert r["operations"]["forecast"]["count"] == 6
    assert [x["http_status"] for x in r["events"]] == [200,200,200,422,400,413,503,500]
    assert "private-marker" not in json.dumps(r)


def test_native_contract_pipeline(root, monkeypatch):
    from grid_demand import pipeline, pipeline_evidence
    from grid_demand.pipeline_contract import PipelineConfig
    c = om.Collector()
    run = pm.run_monitored_pipeline(PipelineConfig(root), c)
    manifest = pipeline_evidence.check_run(run)
    expected = set(pipeline_evidence.ARTIFACTS) | {"manifest.json"}
    assert {p.name for p in run.iterdir()} == expected
    before = {p.name:p.read_bytes() for p in run.iterdir()}
    r = c.report()
    assert r["complete"] and r["retained_event_count"] == 6
    assert [x["duration_ns"] for x in r["events"] if x["operation"]=="stage"] == [s["duration_ns"] for s in manifest["stages"]]
    assert all(x["execution_id"]==run.name for x in r["events"])
    def fail():
        raise RuntimeError("private-marker")
    monkeypatch.setattr(pipeline,"make_request",fail)
    with pytest.raises(pipeline.RunFailed) as err:
        pm.run_monitored_pipeline(PipelineConfig(root), c)
    assert err.value.stage == "P02"
    r = c.report()
    assert r["complete"] and r["retained_event_count"] == 9
    assert r["events"][-1]["stage"] == "P02" and r["events"][-1]["outcome"] == "EXECUTION_FAILURE"
    assert {p.name:p.read_bytes() for p in run.iterdir()} == before
    assert "private-marker" not in json.dumps(r)
