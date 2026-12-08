"""Bounded CI-equivalent checks. No deployment, registry upload, or model evaluation."""
import argparse
import copy
from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from prepare_forecast_context import (SOURCE_HASHES, copy_allowlist, need, read_plain, sha, safe)
from prepare_forecast_context import prepare as prepare_forecast
from prepare_batch_context import BATCH_SOURCES, prepare as prepare_batch

TEST_MODULES = tuple("tests/" + n + ".py" for n in (
    "test_batch_summary", "test_cli", "test_cli_invalid_records", "test_cli_output",
    "test_csv_io", "test_csv_schema", "test_validation", "test_workflow",
    "test_grid_demand_forecast_contract", "test_grid_demand_forecasting_core_draft",
    "test_grid_demand_serving", "test_forecast_api", "test_ci_tooling",
    "test_forecast_pipeline"))
# Offline pipeline sources are Python-regression inputs, not Docker build inputs.
PIPELINE_SOURCES = (
    "grid_demand/pipeline_contract.py",
    "grid_demand/pipeline_fixture.py",
    "grid_demand/pipeline_verification.py",
    "grid_demand/pipeline_evidence.py",
    "grid_demand/pipeline.py",
    "scripts/run_forecast_pipeline.py",
)
TOOL_SOURCES = tuple("scripts/" + n + ".py" for n in (
    "prepare_forecast_context", "prepare_batch_context", "run_ci_checks"))
PORT = 18081


def execute(args, *, cwd, timeout, env=None, capture=False):
    return subprocess.run(args, cwd=cwd, timeout=timeout, check=True, env=env,
                          capture_output=capture, text=True).stdout


def test_environment():
    # No inherited API tokens, pytest configuration, or external import paths.
    allow = {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL"}
    env = {k: v for k, v in os.environ.items() if k.upper() in allow}
    env.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1")
    return env


def python_tests(repo, work):
    stage = work / "python-stage"
    names = BATCH_SOURCES + tuple(SOURCE_HASHES) + PIPELINE_SOURCES + TEST_MODULES + TOOL_SOURCES
    hashes = copy_allowlist(repo, stage, names)
    print("PYTHON INPUT FINGERPRINTS:", json.dumps(hashes, sort_keys=True), flush=True)
    cfg = work / "pytest.ini"
    cfg.write_text("[pytest]\n", encoding="utf-8")
    execute([sys.executable, "-B", "-m", "pytest", "-q", "-c", str(cfg),
             "--noconftest", "-p", "no:cacheprovider", "--basetemp", str(work / "pytest-temp"),
             *TEST_MODULES], cwd=stage, timeout=180, env=test_environment())
    for n, digest in hashes.items():
        need(sha(read_plain(repo / n)) == digest, "Original input changed")
    print("ALLOWLISTED PYTHON TESTS: PASS", flush=True)


class Docker:
    def __init__(self, context, work):
        need(context in {"default", "desktop-linux"}, "Unsupported Docker context")
        need(not any(os.environ.get(k) for k in ("DOCKER_HOST", "DOCKER_CONTEXT", "BUILDX_BUILDER", "BUILDKIT_HOST", "DOCKER_CONFIG")), "Docker environment override prohibited")
        exe = shutil.which("docker.exe" if os.name == "nt" else "docker")
        need(exe is not None, "Docker CLI unavailable")
        self.base = [exe, "--context", context]
        self.work = work
        self.context = context
        endpoint = self.call("context", "inspect", context, "--format", "{{.Endpoints.docker.Host}}", capture=True).strip()
        allowed = {"unix:///var/run/docker.sock", "npipe:////./pipe/dockerDesktopLinuxEngine"}
        need(endpoint in allowed, "Expected local Docker endpoint")
        platform = self.call("version", "--format", "{{.Server.Os}}/{{.Server.Arch}}", capture=True).strip()
        need(platform == "linux/amd64", "Expected Linux AMD64 engine")
        builder = self.call("buildx", "inspect", context, capture=True)
        validate_builder(builder, context, endpoint)

    def call(self, *args, timeout=30, capture=False):
        return execute([*self.base, *args], cwd=self.work, timeout=timeout, capture=capture)


def validate_builder(raw, context, endpoint):
    def fields(label):
        return re.findall(r"^\s*" + re.escape(label) + r":\s*(.*?)\s*$", raw, re.MULTILINE)
    need(fields("Driver") == ["docker"], "Nonlocal builder driver")
    need(fields("Status") == ["running"] and len(fields("Endpoint")) == 1
         and fields("Endpoint")[0] in {context, endpoint}, "Unexpected builder node")
    names = fields("Name")
    need(len(names) == 2 and names[0] == context, "Unexpected builder inventory")


def stamp(t):
    return t.isoformat(timespec='seconds').replace('+00:00','Z')


def fixture():
    # Fictional 2028 leap-day origin; distinct values in each lag window.
    t = datetime(2028,2,29,tzinfo=timezone.utc)
    rows = [{'period_utc':stamp(t+timedelta(hours=h-lag)), 'demand_mwh':100*lag+h} for lag in (48,168) for h in range(1,25)]
    rows.reverse()
    request = {'origin_utc':stamp(t),'observations':rows}
    expected = {'schema_version':'v1','region':'PJM','measurement_type':'D','unit':'MWh','origin_utc':stamp(t),'source_cutoff_utc':stamp(t-timedelta(hours=24)),'model_id':'synthetic_weekly_naive_v1','execution_mode':'synthetic','forecasts':[{'horizon':h,'target_period_utc':stamp(t+timedelta(hours=h)),'predicted_mwh':16800+h} for h in range(1,25)]}
    return request, expected


def http(method,path,body=None,content_type='application/json'):
    # HTTPConnection bypasses proxy environment and does not follow redirects.
    conn = HTTPConnection('127.0.0.1', PORT, timeout=5)
    try:
        conn.request(method,path,body=body,headers={'Content-Type':content_type} if body is not None else {})
        resp = conn.getresponse()
        raw = resp.read(65537)
        need(len(raw)<=65536, 'HTTP response exceeds bound')
        need(resp.getheader('Content-Type','').split(';')[0].strip().lower()=='application/json','Expected JSON HTTP response')
        return resp.status,json.loads(raw)
    finally:
        conn.close()


def encoded(obj):
    return json.dumps(obj, allow_nan=False, separators=(',',':')).encode('utf-8')


def verify_forecast(status, result, expected):
    need(status==200 and result==expected,'Forecast HTTP contract or numerical mismatch')
    for row in result['forecasts']:
        need(type(row['horizon']) is int and type(row['predicted_mwh']) in (int,float), 'Invalid forecast numeric types')


def http_suite():
    request, expected = fixture()
    status, value = http('GET','/health')
    need((status,value)==(200,{'status':'ok'}),'Liveness mismatch')
    status, value = http('GET','/ready')
    need((status,value)==(200,{'status':'ready','model_id':'synthetic_weekly_naive_v1','execution_mode':'synthetic'}),'Readiness mismatch')
    status, result = http('POST','/v1/forecast',encoded(request))
    verify_forecast(status,result,expected)
    records = [{'name':'health','status':200},{'name':'ready','status':200},{'name':'valid forecast','status':200,'horizons':24}]
    for label,change,code in [
        ('missing observation',lambda p:p['observations'].pop(),'MISSING_REQUIRED_OBSERVATION'),
        ('duplicate observation',lambda p:p['observations'][0].update(period_utc=p['observations'][1]['period_utc']),'DUPLICATE_OBSERVATION'),
        ('after cutoff',lambda p:p['observations'][0].update(period_utc=p['origin_utc']),'OBSERVATION_AFTER_CUTOFF'),
        ('boolean demand',lambda p:p['observations'][0].update(demand_mwh=True),'INVALID_DEMAND'),
        ('extra field',lambda p:p.update(secret_field='SYNTHETIC_DO_NOT_ECHO'),'INVALID_REQUEST_FIELDS')]:
        invalid=copy.deepcopy(request); change(invalid)
        s,v=http('POST','/v1/forecast',encoded(invalid))
        validate_error(s,v,422,code)
        records.append({'name':label,'status':s,'code':code})
    for label,body,typ,expected_status,code in [
        ('malformed JSON',b'{','application/json',400,'INVALID_JSON'),
        ('duplicate JSON key',b'{"a":1,"a":2}','application/json',400,'INVALID_JSON'),
        ('oversized body',b' '*16385,'application/json',413,'REQUEST_TOO_LARGE'),
        ('wrong content type',b'{}','text/plain',400,'INVALID_CONTENT_TYPE')]:
        s,v=http('POST','/v1/forecast',body,typ)
        validate_error(s,v,expected_status,code)
        records.append({'name':label,'status':s,'code':code})
    s,v=http('POST','/v1/forecast',encoded(request))
    verify_forecast(s,v,expected)
    records.append({'name':'valid forecast after rejections','status':200,'horizons':24})
    for row in records: print('HTTP PASS:',row['name'],row['status'],row.get('code',''),flush=True)
    return {'checks':records,'synthetic_request':request,'expected_forecast':expected,'actual_forecast':result}


def validate_error(status, value, expected_status, code):
    need(status==expected_status and type(value) is dict and set(value)=={'error'} and type(value['error']) is dict and set(value['error'])=={'code','message'} and value['error']['code']==code and type(value['error']['message']) is str and bool(value['error']['message']), 'Unexpected error response: '+code)
    need('SYNTHETIC_DO_NOT_ECHO' not in json.dumps(value) and 'secret_field' not in json.dumps(value),'Input leaked in error')



def inspect_container(d, name, image_id):
    value = json.loads(d.call("container", "inspect", name, capture=True))
    need(len(value) == 1 and value[0]["Image"] == image_id, "Container image mismatch")
    return value[0]


def wait_health(d, name, image_id):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        state = inspect_container(d, name, image_id)["State"]
        need(state["Running"], "Container terminated before health")
        health = state.get("Health", {}).get("Status")
        if health == "healthy":
            return
        need(health != "unhealthy", "Container unhealthy")
        time.sleep(2)
    raise RuntimeError("Container health timeout")


def build(d, directory, filename, tag):
    iid = d.work / (tag.split(":")[-1] + ".iid")
    d.call("buildx", "build", "--builder", d.context, "--platform", "linux/amd64",
           "--load", "--pull=false", "--no-cache", "--progress=plain", "--iidfile", str(iid),
           "-f", str(directory / filename), "-t", tag, str(directory), timeout=600)
    image_id = iid.read_text().strip()
    need(re.fullmatch(r"sha256:[0-9a-f]{64}", image_id) is not None, "Invalid image identity")
    actual = d.call("image", "inspect", tag, "--format", "{{.Id}}", capture=True).strip()
    need(actual == image_id, "Built tag identity mismatch")
    print("BUILT IMAGE:", tag, image_id, flush=True)
    return image_id


def cleanup(d, name, image_id, token, launched=False):
    result = subprocess.run([*d.base,"container","inspect",name], cwd=d.work,
                            capture_output=True, text=True, timeout=30)
    if result.returncode == 0:
        item = json.loads(result.stdout)[0]
        need(item["Image"] == image_id and item["Config"]["Labels"].get("lab.ci.run") == token,
             "Refusing cleanup of unowned container")
        if item["State"]["Running"]:
            d.call("stop", "--time", "10", name, timeout=30)
        stopped = inspect_container(d, name, image_id)
        need(not stopped["State"]["Running"], "Shutdown unconfirmed")
        d.call("rm", name)
        print("CONTAINER CLEANUP: PASS", name, flush=True)
    elif launched or "no such" not in result.stderr.lower():
        raise RuntimeError("Container cleanup status unconfirmed: " + name)


def containers(repo, work, context):
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", PORT))
    batch, forecast = work / "batch", work / "forecast"
    bm = prepare_batch(repo, batch)
    fm = prepare_forecast(repo, forecast, "ci")
    print("BUILD INPUT FINGERPRINTS:", json.dumps({**bm, **fm}, sort_keys=True), flush=True)
    d = Docker(context, work)
    token = uuid.uuid4().hex
    batch_id = build(d, batch, "Dockerfile", "batch-ci:" + token + "-batch")
    sample = work / "sample"
    sample.mkdir()
    (sample / "sample.csv").write_text("status\nsuccess\nfailed\nsuccess\n", encoding="utf-8")
    batch_name = "batch-ci-" + token
    batch_launched = False
    try:
        output = d.call("run", "--name", batch_name, "--label", "lab.ci.run="+token,
                        "--pull=never", "--network=none", "--mount",
                        f"type=bind,source={sample},target=/data,readonly", batch_id, "/data/sample.csv", capture=True)
        batch_launched = True
    finally:
        cleanup(d, batch_name, batch_id, token, batch_launched)
    need(json.loads(output) == {"total":3,"success":2,"failed":1}, "Batch container regression mismatch")
    print("BATCH CONTAINER REGRESSION: PASS", flush=True)
    forecast_id = build(d, forecast, "Dockerfile.forecast", "forecast-ci:" + token + "-forecast")
    name = "forecast-ci-" + token
    launched = False
    try:
        d.call("run", "--detach", "--name", name, "--label", "lab.ci.run="+token,
               "--pull=never", "--publish", f"127.0.0.1:{PORT}:8000", "--read-only", "--cap-drop=ALL",
               "--security-opt", "no-new-privileges=true", "--memory", "512m", "--cpus", "1", "--pids-limit", "128", forecast_id)
        launched = True
        wait_health(d, name, forecast_id)
        item = inspect_container(d, name, forecast_id)
        need(item["Config"]["User"] == "10001:10001", "Unexpected forecast user")
        need(item["NetworkSettings"]["Ports"].get("8000/tcp") == [{"HostIp":"127.0.0.1","HostPort":str(PORT)}], "Unexpected port binding")
        host = item["HostConfig"]
        need(host["ReadonlyRootfs"] and "ALL" in host["CapDrop"] and
             any(x.startswith("no-new-privileges") for x in host["SecurityOpt"]) and
             not item["Mounts"], "Runtime restrictions mismatch")
        need(host["Memory"] == 512*1024*1024 and host["NanoCpus"] == 1_000_000_000
             and host["PidsLimit"] == 128, "Resource limits mismatch")
        actual_uid = d.call("exec", name, "python", "-c", "import os; print(os.getuid(), os.getgid())", capture=True).strip()
        need(actual_uid == "10001 10001", "Runtime user mismatch")
        report = http_suite()
        need(len(report["checks"]) == 13, "Incomplete HTTP checks")
        print("FORECAST HTTP CHECKS: 13 PASS; 24 HORIZONS VERIFIED", flush=True)
    finally:
        cleanup(d, name, forecast_id, token, launched)
    for n, digest in {**bm, **fm}.items():
        need(sha(read_plain(repo / n)) == digest, "Original build input changed")
    print("CONTAINER CHECKS: PASS", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--phase", choices=("tests", "containers"), required=True)
    p.add_argument("--docker-context", choices=("default", "desktop-linux"), default="default")
    p.add_argument("--work-dir", type=Path, help="Optional fresh external evidence directory; retained on failure")
    args = p.parse_args()
    safe(args.repo, directory=True)

    def run(work):
        if args.phase == "tests":
            python_tests(args.repo, work)
        else:
            containers(args.repo, work, args.docker_context)

    if args.work_dir is not None:
        work = args.work_dir
        safe(work.parent, directory=True)
        need(work.is_absolute() and ".." not in work.parts and
             not work.is_relative_to(args.repo) and not args.repo.is_relative_to(work),
             "Evidence directory must be outside repository")
        work.mkdir(exist_ok=False)
        run(work)
    else:
        with tempfile.TemporaryDirectory(prefix="production-ml-ci-") as temp:
            run(Path(temp).absolute())


if __name__ == "__main__":
    main()
