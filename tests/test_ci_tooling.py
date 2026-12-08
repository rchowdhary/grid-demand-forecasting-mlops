"""Artifact-independent tests for CI preparation and verification controls."""
import hashlib
import os
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import prepare_forecast_context as f
import prepare_batch_context as b
import run_ci_checks as r

@pytest.fixture
def repo(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    for n in tuple(f.SOURCE_HASHES | f.CONFIG_HASHES) + b.BATCH_SOURCES + ('Dockerfile',):
        p = root / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(n.encode())
    (root / 'protected').mkdir()
    (root / 'protected' / 'fictional-secret').write_text('not for build')
    return root


def test_forecast_ci_copies_only_allowlist(repo, tmp_path):
    dest = tmp_path / 'forecast'
    assert set(f.prepare(repo, dest, 'ci')) == set(f.SOURCE_HASHES | f.CONFIG_HASHES)
    assert f.inventory(dest) == set(f.SOURCE_HASHES | f.CONFIG_HASHES)


def test_development_change_allowed(repo, tmp_path):
    p = repo / 'forecast_api/main.py'
    p.write_bytes(b'changed source')
    hashes = f.prepare(repo, tmp_path / 'forecast', 'ci')
    assert hashes['forecast_api/main.py'] == hashlib.sha256(b'changed source').hexdigest()


def test_release_rejects_nonmatching_sources(repo, tmp_path):
    dest = tmp_path / 'forecast'
    with pytest.raises(RuntimeError, match='Release fingerprint'):
        f.prepare(repo, dest)
    assert not dest.exists()


def test_release_accepts_matching_fixture(repo, tmp_path, monkeypatch):
    for name in ('SOURCE_HASHES', 'CONFIG_HASHES'):
        monkeypatch.setattr(f, name, {n:f.sha((repo/n).read_bytes()) for n in getattr(f,name)})
    assert len(f.prepare(repo, tmp_path / 'forecast')) == 12


def test_batch_context(repo, tmp_path):
    dest = tmp_path / 'batch'
    assert set(b.prepare(repo, dest)) == set(b.BATCH_SOURCES + ('Dockerfile',))
    assert f.inventory(dest) == set(b.BATCH_SOURCES + ('Dockerfile',))


def test_missing_input(repo, tmp_path):
    (repo/'forecast_api/main.py').unlink()
    with pytest.raises(FileNotFoundError):
        f.prepare(repo, tmp_path/'forecast', 'ci')
    assert not (tmp_path/'forecast').exists()


def test_existing_destination(repo, tmp_path):
    dest=tmp_path/'forecast'; dest.mkdir()
    with pytest.raises(RuntimeError, match='already exists'):
        f.prepare(repo,dest,'ci')


def test_internal_destination(repo):
    with pytest.raises(RuntimeError, match='outside repository'):
        f.prepare(repo,repo/'forecast','ci')


def test_unknown_mode(repo, tmp_path):
    with pytest.raises(RuntimeError, match='Unknown'):
        f.prepare(repo,tmp_path/'forecast','other')


def test_symlink_rejected(repo, tmp_path):
    p=repo/'forecast_api/main.py'; p.unlink()
    try:
        p.symlink_to(repo/'protected/fictional-secret')
    except OSError:
        pytest.skip('symlink creation unavailable on host')
    with pytest.raises(RuntimeError, match='Linked'):
        f.prepare(repo,tmp_path/'forecast','ci')


@pytest.mark.parametrize('names', [('a','a'),('../escape',),('/absolute',),('C:relative',),('C:/absolute',),('a\\b',),('.',)])
def test_bad_allowlists(repo, tmp_path, names):
    with pytest.raises(RuntimeError):
        f.copy_allowlist(repo,tmp_path/'stage',names)


def test_environment_excludes_credentials(monkeypatch):
    for n in ('EIA_API_KEY','PYTHONPATH','PYTEST_ADDOPTS','GITHUB_TOKEN'):
        monkeypatch.setenv(n,'fictional')
        assert n not in r.test_environment()
    assert r.test_environment()['PYTEST_DISABLE_PLUGIN_AUTOLOAD']=='1'


EXPECTED_TESTS = (
    'tests/test_batch_summary.py',
    'tests/test_cli.py',
    'tests/test_cli_invalid_records.py',
    'tests/test_cli_output.py',
    'tests/test_csv_io.py',
    'tests/test_csv_schema.py',
    'tests/test_validation.py',
    'tests/test_workflow.py',
    'tests/test_grid_demand_forecast_contract.py',
    'tests/test_grid_demand_forecasting_core_draft.py',
    'tests/test_grid_demand_serving.py',
    'tests/test_forecast_api.py',
    'tests/test_ci_tooling.py',
    'tests/test_forecast_pipeline.py',
)
EXPECTED_PIPELINE = (
    'grid_demand/pipeline_contract.py',
    'grid_demand/pipeline_fixture.py',
    'grid_demand/pipeline_verification.py',
    'grid_demand/pipeline_evidence.py',
    'grid_demand/pipeline.py',
    'scripts/run_forecast_pipeline.py',
)
EXPECTED_PYTHON_STAGE = (
    'batch_processing/__init__.py',
    'batch_processing/__main__.py',
    'batch_processing/batch_summary.py',
    'batch_processing/csv_io.py',
    'batch_processing/validation.py',
    'batch_processing/workflow.py',
    'forecast_api/__init__.py',
    'forecast_api/main.py',
    'forecast_api/schemas.py',
    'grid_demand/__init__.py',
    'grid_demand/forecast_contract.py',
    'grid_demand/forecasting_core.py',
    'grid_demand/serving_contract.py',
    'grid_demand/serving_features.py',
    'grid_demand/serving_predictor.py',
    *EXPECTED_PIPELINE,
    *EXPECTED_TESTS,
    'scripts/prepare_forecast_context.py',
    'scripts/prepare_batch_context.py',
    'scripts/run_ci_checks.py',
)


def test_regression_allowlist():
    assert r.TEST_MODULES == EXPECTED_TESTS
    assert r.PIPELINE_SOURCES == EXPECTED_PIPELINE
    assert len(EXPECTED_TESTS) == len(set(EXPECTED_TESTS)) == 14
    assert set(EXPECTED_PIPELINE).isdisjoint(f.SOURCE_HASHES | f.CONFIG_HASHES)
    assert set(EXPECTED_PIPELINE).isdisjoint(b.BATCH_SOURCES)


@pytest.fixture
def python_stage_inputs(repo):
    for name in EXPECTED_PYTHON_STAGE:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(name.encode('ascii'))
    return repo


def test_python_stage_inventory_and_execution(python_stage_inputs, tmp_path, monkeypatch):
    repo = python_stage_inputs
    work = tmp_path / 'external-ci-work'
    work.mkdir()
    stage = work / 'python-stage'
    calls = []
    for name in ('EIA_API_KEY', 'GITHUB_TOKEN', 'PYTHONPATH', 'PYTEST_ADDOPTS'):
        monkeypatch.setenv(name, 'fictional')
    expected_hashes = {name: f.sha((repo / name).read_bytes())
                       for name in EXPECTED_PYTHON_STAGE}

    def inspect_execution(args, *, cwd, timeout, env):
        calls.append(args)
        assert cwd == stage and timeout == 180
        assert args == [sys.executable, '-B', '-m', 'pytest', '-q', '-c',
                        str(work / 'pytest.ini'), '--noconftest', '-p',
                        'no:cacheprovider', '--basetemp', str(work / 'pytest-temp'),
                        *EXPECTED_TESTS]
        assert len(EXPECTED_PYTHON_STAGE) == len(set(EXPECTED_PYTHON_STAGE)) == 38
        assert f.inventory(stage) == set(EXPECTED_PYTHON_STAGE)
        assert {name: f.sha((stage / name).read_bytes())
                for name in EXPECTED_PYTHON_STAGE} == expected_hashes
        assert (work / 'pytest.ini').read_text(encoding='utf-8') == '[pytest]\n'
        assert not work.is_relative_to(repo)
        assert not (work / 'pytest-temp').is_relative_to(stage)
        assert all(name not in env for name in ('EIA_API_KEY', 'GITHUB_TOKEN',
                                               'PYTHONPATH', 'PYTEST_ADDOPTS'))
        assert env['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] == '1'
        assert env['PYTHONDONTWRITEBYTECODE'] == '1'

    monkeypatch.setattr(r, 'execute', inspect_execution)
    r.python_tests(repo, work)
    assert len(calls) == 1
    assert {name: f.sha((repo / name).read_bytes())
            for name in EXPECTED_PYTHON_STAGE} == expected_hashes


def test_python_stage_missing_pipeline_source(python_stage_inputs, tmp_path, monkeypatch):
    repo = python_stage_inputs
    (repo / 'grid_demand/pipeline_evidence.py').unlink()
    work = tmp_path / 'external-ci-work'
    work.mkdir()

    def unexpected(*args, **kwargs):
        pytest.fail('Test execution must not start with a missing source')

    monkeypatch.setattr(r, 'execute', unexpected)
    with pytest.raises(FileNotFoundError):
        r.python_tests(repo, work)
    assert not list(work.iterdir())


BUILDER='Name: default\nDriver: docker\nNodes:\nName: default\nEndpoint: default\nStatus: running\n'

def test_local_builder():
    r.validate_builder(BUILDER,'default','unix:///var/run/docker.sock')


@pytest.mark.parametrize('raw', [BUILDER.replace('Driver: docker','Driver: remote'), BUILDER.replace('Endpoint: default','Endpoint: tcp://remote:2375'), BUILDER.replace('Status: running','Status: stopped'), BUILDER+'Name: another\nEndpoint: default\nStatus: running\n'])
def test_bad_builders(raw):
    with pytest.raises(RuntimeError):
        r.validate_builder(raw,'default','unix:///var/run/docker.sock')


def test_independent_forecast_fixture():
    request, expected = r.fixture()
    assert len(request['observations'])==48
    assert len({x['period_utc'] for x in request['observations']})==48
    assert expected['source_cutoff_utc']=='2028-02-28T00:00:00Z'
    assert [x['predicted_mwh'] for x in expected['forecasts']]==list(range(16801,16825))
    r.verify_forecast(200,expected,expected)


def test_wrong_forecast_rejected():
    import copy
    _, expected=r.fixture(); actual=copy.deepcopy(expected)
    actual['forecasts'][0]['predicted_mwh']=0
    with pytest.raises(RuntimeError):
        r.verify_forecast(200,actual,expected)


def test_error_redaction():
    with pytest.raises(RuntimeError):
        r.validate_error(422,{'error':{'code':'X','message':'SYNTHETIC_DO_NOT_ECHO'}},422,'X')


def test_cleanup_refuses_unowned_container(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace
    def forbidden(*args, **kwargs):
        pytest.fail('Unexpected Docker mutation')
    docker=SimpleNamespace(base=['fictional-docker'],work=tmp_path,call=forbidden)
    fake=[{'Image':'different-image','Config':{'Labels':{'lab.ci.run':'different-token'}}}]
    monkeypatch.setattr(r.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=0,stdout=json.dumps(fake),stderr=''))
    with pytest.raises(RuntimeError,match='unowned'):
        r.cleanup(docker,'fictional-name','expected-id','expected-token')


def test_cleanup_engine_failure_not_silenced(monkeypatch, tmp_path):
    from types import SimpleNamespace
    docker=SimpleNamespace(base=['fictional-docker'],work=tmp_path)
    monkeypatch.setattr(r.subprocess,'run',lambda *a,**k:SimpleNamespace(returncode=1,stdout='',stderr='engine unreachable'))
    with pytest.raises(RuntimeError,match='unconfirmed'):
        r.cleanup(docker,'fictional-name','expected-id','expected-token')
