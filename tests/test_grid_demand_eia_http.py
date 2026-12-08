import asyncio
from datetime import datetime, timedelta, timezone
import logging
import socket
import ssl

import httpx
import pytest

from grid_demand.eia_http import (ENDPOINT, ExtractionError, HttpPolicy, _retry_after,
                                  _trace_enabled)
from grid_demand.eia_source import ExtractionWindow
from grid_demand.extraction import extract_mocked, extract_live

KEY = 'synthetic-key-never-real-12345'
START = datetime(2024, 1, 1, tzinfo=timezone.utc)
WINDOW = ExtractionWindow(START, START + timedelta(hours=2))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail('unexpected network access')
    # Windows ProactorEventLoop creates an internal TCP loopback socketpair.
    # Initialize the standard event loop before blocking connections; keep the
    # guard active during all test coroutines and runner teardown.
    with monkeypatch.context() as guard:
        with asyncio.Runner() as runner:
            runner.get_loop()
            guard.setattr(socket.socket, 'connect', deny)
            guard.setattr(socket.socket, 'connect_ex', deny)
            guard.setattr(socket, 'getaddrinfo', deny)
            yield runner


def row(index=0, **extra):
    return {'period': (START + timedelta(hours=index)).strftime('%Y-%m-%dT%H'),
            'respondent': 'PJM', 'type': 'D', 'value-units': 'megawatthours',
            'value': '1000', **extra}


def response(rows=None, total=None, **extra):
    rows = [row(), row(1)] if rows is None else rows
    return httpx.Response(200, json={'apiVersion': '2.1', 'response': {
        'total': len(rows) if total is None else total, 'data': rows}, **extra})


class Clock:
    def __init__(self):
        self.t = 0
        self.delays = []

    def monotonic(self):
        return self.t

    async def sleep(self, delay):
        self.delays.append(delay)
        self.t += delay

    def utcnow(self):
        return START + timedelta(seconds=self.t)


@pytest.fixture
def run(no_network):
    def execute(handler, *, policy=HttpPolicy(), clock=None):
        c = clock or Clock()
        return no_network.run(extract_mocked(WINDOW, api_key=KEY, transport=httpx.MockTransport(handler),
                                             policy=policy, monotonic=c.monotonic, utcnow=c.utcnow,
                                             sleep=c.sleep, jitter=lambda: 0))
    return execute


def test_allowlisted_parameters_and_timeout(run, caplog):
    def handler(req):
        assert str(req.url.copy_with(query=None)) == ENDPOINT
        assert req.method == 'GET'
        assert dict(req.url.params) == {'api_key': KEY, 'frequency': 'hourly', 'data[0]': 'value',
            'facets[respondent][]': 'PJM', 'facets[type][]': 'D', 'start': '2024-01-01T00',
            'end': '2024-01-01T01', 'sort[0][column]': 'period', 'sort[0][direction]': 'asc',
            'offset': '0', 'length': '1000'}
        assert req.extensions['timeout']['connect'] == 5
        assert req.extensions['timeout']['read'] == 30
        assert req.headers['accept-encoding'] == 'identity'
        return response(request={'api_key': KEY})
    with caplog.at_level(logging.DEBUG):
        candidate = run(handler)
    assert KEY not in caplog.text
    assert all(KEY.encode() not in b for b in (candidate.raw_records_json, candidate.canonical_records_json, candidate.manifest_json))


@pytest.mark.parametrize('code', [408,429,500,502,503,504])
def test_retryable_status(run, code):
    calls = []
    c = Clock()
    def handler(req):
        calls.append(c.t)
        return httpx.Response(code) if len(calls) <= 3 else response()
    result = run(handler, clock=c)
    assert calls == [0,1,3,7]
    assert b'"attempts":4' in result.manifest_json


@pytest.mark.parametrize('code', [201, 301, 302, 307, 400, 401, 403, 404, 418, 501])
def test_nonretryable_status(run, code):
    calls = []
    def handler(req):
        calls.append(req)
        return httpx.Response(code, headers={'Location': 'https://elsewhere.invalid/'})
    with pytest.raises(ExtractionError) as e:
        run(handler)
    assert e.value.status == code and len(calls) == 1
    assert KEY not in str(e.value)


@pytest.mark.parametrize('header,delay', [('5',5), ('Mon, 01 Jan 2024 00:00:06 GMT',6), ('bad',1), ('0',1)])
def test_retry_after(run, header, delay):
    calls = []
    c = Clock()
    def handler(req):
        calls.append(c.t)
        return httpx.Response(429, headers={'Retry-After':header}) if len(calls)==1 else response()
    run(handler, clock=c)
    assert calls == [0,delay]


@pytest.mark.parametrize('header,deadline,code', [('61',300,'retry_after_limit'), ('5',4,'deadline_exhausted')])
def test_retry_after_never_shortened(run, header, deadline, code):
    with pytest.raises(ExtractionError) as e:
        run(lambda r: httpx.Response(429, headers={'Retry-After':header}), policy=HttpPolicy(deadline=deadline))
    assert e.value.code == code


@pytest.mark.parametrize('cls', [httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadError, httpx.ReadTimeout, httpx.RemoteProtocolError])
def test_transient_transport_and_safe_exception(run, cls):
    calls=[]
    def handler(req):
        calls.append(1)
        raise cls(KEY, request=req)
    with pytest.raises(ExtractionError) as e:
        run(handler)
    assert e.value.code == 'retry_exhausted' and len(calls)==4
    assert KEY not in repr(e.value) and e.value.__context__ is None


def test_tls_failure_not_retried(run):
    calls=[]
    def handler(req):
        calls.append(1)
        try:
            raise ssl.SSLCertVerificationError(KEY)
        except ssl.SSLError as exc:
            raise httpx.ConnectError(KEY, request=req) from exc
    with pytest.raises(ExtractionError) as e:
        run(handler)
    assert e.value.code == 'tls_failure' and len(calls)==1 and e.value.__context__ is None


@pytest.mark.parametrize('data', [b'{', b'{"x":1,"x":2}', b'{"x":NaN}', b'{"response":{"data":[1e999]}}'])
def test_invalid_json(run, data):
    with pytest.raises(ExtractionError) as e:
        run(lambda r: httpx.Response(200, content=data))
    assert e.value.code == 'unsafe_or_invalid_json'


@pytest.mark.parametrize('headers,code', [({'Content-Encoding':'gzip'}, 'unsupported_content_encoding'), ({'Content-Length':'9999'},'response_size_limit')])
def test_header_safeguards(run, headers, code):
    with pytest.raises(ExtractionError) as e:
        run(lambda r: httpx.Response(200, headers=headers, stream=Chunks([b'{}'])), policy=HttpPolicy(page_bytes=100))
    assert e.value.code == code


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False
    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
    async def aclose(self):
        self.closed = True


def test_streaming_limit_closes_response(run):
    stream = Chunks([b'x'*60,b'y'*60,b'z'])
    with pytest.raises(ExtractionError) as e:
        run(lambda r: httpx.Response(200, stream=stream), policy=HttpPolicy(page_bytes=100))
    assert e.value.code == 'response_size_limit' and stream.closed


def test_cumulative_limit(run):
    with pytest.raises(ExtractionError) as e:
        run(lambda r: response([row(int(r.url.params['offset']))],total=2),
            policy=HttpPolicy(page_size=1,total_bytes=250))
    assert e.value.code == 'response_size_limit'


def test_async_deadline_enforced(run):
    async def hang(req):
        await asyncio.sleep(10)
    with pytest.raises(ExtractionError) as e:
        run(hang, policy=HttpPolicy(deadline=.02))
    assert e.value.code == 'deadline_exhausted'


def test_secret_refused_in_retained_record(run):
    with pytest.raises(ExtractionError) as e:
        run(lambda r: response([row(note=KEY)],total=1))
    assert KEY not in str(e.value)


@pytest.mark.parametrize('kwargs', [{'page_size':True},{'page_size':1001},{'page_limit':17}, {'deadline':float('nan')},{'interval':.5},{'attempts':5}])
def test_policy_limits(kwargs):
    with pytest.raises(ExtractionError):
        HttpPolicy(**kwargs)


def test_live_gated_and_mock_type_checked(no_network):
    with pytest.raises(ExtractionError,match='live_extraction_not_enabled'):
        no_network.run(extract_live(WINDOW,api_key=KEY))
    with pytest.raises(ExtractionError,match='mock_transport_required'):
        no_network.run(extract_mocked(WINDOW,api_key=KEY,transport=object()))


def test_debug_logging_detected(caplog):
    with caplog.at_level(logging.DEBUG,logger='httpcore.connection'):
        assert _trace_enabled()


def test_live_configuration_and_debug_gate_without_network(no_network, monkeypatch, caplog):
    import grid_demand.extraction as extraction
    calls=[]
    class NeverRequest:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): return None
        async def handle_async_request(self, req):
            pytest.fail('debug gate failed to prevent request')
    def constructor(**kwargs):
        calls.append(kwargs)
        return NeverRequest()
    monkeypatch.setattr(extraction.httpx,'AsyncHTTPTransport',constructor)
    with caplog.at_level(logging.DEBUG,logger='httpcore.connection'):
        with pytest.raises(ExtractionError,match='unsafe_http_debug_logging'):
            no_network.run(extract_live(WINDOW,api_key=KEY,allow_live=True))
    assert len(calls)==1
    assert calls[0]['verify'] is True and calls[0]['trust_env'] is False and calls[0]['retries']==0
    assert KEY not in caplog.text


def test_partial_stream_retry_and_accounting(run):
    class Broken(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'x'*50
            raise httpx.ReadError(KEY)
        async def aclose(self): pass
    calls=[]
    def handler(req):
        calls.append(1)
        return httpx.Response(200,stream=Broken()) if len(calls)==1 else response()
    import json
    result=run(handler)
    r=json.loads(result.manifest_json)['retrieval_receipt']
    assert r['pages'][0]['attempts']==2
    assert r['decoded_bytes_read']==r['pages'][0]['decoded_bytes']+50


def test_network_guard_blocks_connections_and_dns(no_network):
    # No connection is attempted: the patched methods must raise immediately.
    # Loopback is still blocked during the test body, not globally allowlisted.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        for method in (sock.connect, sock.connect_ex):
            for address in (('127.0.0.1', 1), ('192.0.2.1', 443)):
                with pytest.raises(pytest.fail.Exception, match='unexpected network access'):
                    method(address)
    with pytest.raises(pytest.fail.Exception, match='unexpected network access'):
        socket.getaddrinfo('example.invalid', 443)
    async def check_running_loop():
        assert asyncio.get_running_loop() is no_network.get_loop()
    no_network.run(check_running_loop())
