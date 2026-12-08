"""Bounded EIA GET transport. No application-level logging or stored URLs.

The live path assumes process logging configuration is trusted and stable; it
refuses HTTPCore debug tracing. No caller-supplied live transport is accepted.
"""
import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import logging
import math
import random
import ssl
from urllib.parse import quote, quote_plus

import httpx

from .eia_source import ExtractionWindow, ROUTE, SuppliedPage, json_bytes

ENDPOINT = 'https://api.eia.gov' + ROUTE
MAX_PAGES = 16
MAX_RECORDS = 2048
MAX_PAGE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 16 * 1024 * 1024
MAX_ATTEMPTS = 4
MAX_SECONDS = 300
RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class ExtractionError(ValueError):
    """Safe diagnostic only: never includes request, response or library error text."""
    def __init__(self, code, *, status=None, attempts=None):
        self.code, self.status, self.attempts = code, status, attempts
        super().__init__(f'{code}; status={status}; attempts={attempts}')


@dataclass(frozen=True)
class HttpPolicy:
    page_size: int = 1000
    page_limit: int = MAX_PAGES
    record_limit: int = MAX_RECORDS
    page_bytes: int = MAX_PAGE_BYTES
    total_bytes: int = MAX_TOTAL_BYTES
    attempts: int = MAX_ATTEMPTS
    deadline: float = MAX_SECONDS
    connect_timeout: float = 5
    read_timeout: float = 30
    interval: float = 1

    def __post_init__(self):
        for value, limit in ((self.page_size, 1000), (self.page_limit, MAX_PAGES),
                             (self.record_limit, MAX_RECORDS), (self.page_bytes, MAX_PAGE_BYTES),
                             (self.total_bytes, MAX_TOTAL_BYTES), (self.attempts, MAX_ATTEMPTS)):
            if type(value) is not int or not 1 <= value <= limit:
                raise ExtractionError('invalid_policy')
        for value, limit in ((self.deadline, MAX_SECONDS), (self.connect_timeout, 5),
                             (self.read_timeout, 30), (self.interval, 1)):
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= limit:
                raise ExtractionError('invalid_policy')
        if self.interval != 1:
            raise ExtractionError('invalid_pacing_policy')


def _parameters(window, offset, length, key):
    if not isinstance(window, ExtractionWindow) or type(offset) is not int or not 0 <= offset <= MAX_RECORDS or type(length) is not int or not 1 <= length <= 1000:
        raise ExtractionError('invalid_request')
    p = window.request_parameters()
    return {'api_key': key, 'frequency': p['frequency'], 'data[0]': 'value',
            'facets[respondent][]': 'PJM', 'facets[type][]': 'D',
            'start': p['start'], 'end': p['end'], 'sort[0][column]': 'period',
            'sort[0][direction]': 'asc', 'offset': str(offset), 'length': str(length)}


def _retry_after(value, now):
    if value is None:
        return None
    value = value.strip()
    if value.isascii() and value.isdecimal():
        # Avoid unbounded int conversion, but never retry early on large values.
        return 61 if len(value.lstrip('0')) > 2 else int(value.lstrip('0') or '0')
    try:
        stamp = parsedate_to_datetime(value)
        if stamp.tzinfo is None:
            return None
        return max(0, (stamp - now).total_seconds())
    except (ValueError, TypeError, OverflowError):
        return None


def _tls_failure(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ssl.SSLError):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _trace_enabled():
    # Include all instantiated descendants and the parent. Stable logging
    # configuration is part of the cooperating-process trust boundary.
    names = ['httpcore'] + [n for n in logging.Logger.manager.loggerDict if n.startswith('httpcore.')]
    return any(logging.getLogger(n).isEnabledFor(logging.DEBUG) for n in names)


def _unique(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError('duplicate member')
        out[k] = v
    return out


def _nonfinite(_):
    raise ValueError('nonfinite JSON')


def _has_secret(value, key):
    # Check decoded records, not response echoes outside the retained array.
    variants = {key, quote(key, safe=''), quote_plus(key, safe='')}
    if isinstance(value, str):
        return any(v in value for v in variants)
    if isinstance(value, dict):
        return any(_has_secret(k, key) or _has_secret(v, key) for k, v in value.items())
    if isinstance(value, list):
        return any(_has_secret(v, key) for v in value)
    return False


class _Session:
    def __init__(self, transport, key, policy, *, live=False, sleep=asyncio.sleep,
                 monotonic=None, utcnow=None, jitter=None):
        if type(key) is not str or not key.strip() or len(key) > 256 or any(c.isspace() for c in key):
            raise ExtractionError('invalid_credential')
        self.transport, self._key, self.policy, self.live = transport, key, policy, live
        self.sleep = sleep
        self.clock = monotonic or asyncio.get_running_loop().time
        self.utcnow = utcnow or (lambda: datetime.now(timezone.utc))
        self.jitter = jitter or random.random
        self.end = self.clock() + policy.deadline
        self.last = None
        self.total_bytes = 0

    def remaining(self):
        remaining = self.end - self.clock()
        if remaining <= 0:
            raise ExtractionError('deadline_exhausted')
        return remaining

    async def wait(self, delay):
        if delay >= self.remaining():
            raise ExtractionError('deadline_exhausted')
        if delay > 0:
            await self.sleep(delay)
        self.remaining()

    async def page(self, window, offset):
        p = self.policy
        for attempt in range(1, p.attempts + 1):
            if self.last is not None:
                await self.wait(max(0, p.interval - (self.clock() - self.last)))
            remaining = self.remaining()
            timeout = httpx.Timeout(min(p.read_timeout, remaining), connect=min(p.connect_timeout, remaining))
            req = httpx.Request('GET', ENDPOINT, params=_parameters(window, offset, p.page_size, self._key),
                                headers={'Accept': 'application/json', 'Accept-Encoding': 'identity'},
                                extensions={'timeout': timeout.as_dict()})
            if self.live and _trace_enabled():
                raise ExtractionError('unsafe_http_debug_logging')
            self.last = self.clock()
            status = None
            retry_after = None
            code = None
            retry = False
            body = bytearray()
            try:
                # Direct transport usage avoids HTTPX client URL logging,
                # redirect handling, cookies, and environment proxy settings.
                resp = await self.transport.handle_async_request(req)
                try:
                    status = resp.status_code
                    if status != 200:
                        retry = status in RETRY_STATUS
                        code = 'retryable_http_status' if retry else 'http_status_rejected'
                        if retry:
                            retry_after = _retry_after(resp.headers.get('Retry-After'), self.utcnow())
                    else:
                        if resp.headers.get('Content-Encoding', 'identity').lower().strip() != 'identity':
                            raise ExtractionError('unsupported_content_encoding', status=status, attempts=attempt)
                        size = resp.headers.get('Content-Length')
                        if size is not None and (not size.isascii() or not size.isdecimal() or len(size) > 10 or int(size) > p.page_bytes or int(size) > p.total_bytes - self.total_bytes):
                            raise ExtractionError('response_size_limit', status=status, attempts=attempt)
                        chunks = resp.aiter_bytes() if resp.is_stream_consumed else resp.aiter_raw()
                        async for chunk in chunks:
                            self.remaining()
                            self.total_bytes += len(chunk)
                            if len(body) + len(chunk) > p.page_bytes or self.total_bytes > p.total_bytes:
                                raise ExtractionError('response_size_limit', status=status, attempts=attempt)
                            body.extend(chunk)
                finally:
                    await resp.aclose()
            except ExtractionError:
                raise
            except httpx.TransportError as exc:
                tls = _tls_failure(exc)
                retry = not tls and isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.ReadError, httpx.RemoteProtocolError))
                code = 'tls_failure' if tls else ('transient_transport' if retry else 'transport_rejected')
            except Exception:
                code, retry = 'transport_rejected', False
            # Outside exception handler: no credential-bearing exception chain.
            self.remaining()
            if code is None:
                payload = None
                bad = False
                try:
                    payload = json.loads(body, object_pairs_hook=_unique, parse_constant=_nonfinite)
                    rows = payload.get('response', {}).get('data') if isinstance(payload, dict) and isinstance(payload.get('response'), dict) else None
                    if _has_secret(rows, self._key):
                        bad = True
                    # Verify all decoded records are project-serializable (e.g. 1e999).
                    json_bytes(rows)
                except (ValueError, TypeError, OverflowError, RecursionError):
                    bad = True
                if bad:
                    raise ExtractionError('unsafe_or_invalid_json', status=status, attempts=attempt)
                self.remaining()
                return SuppliedPage(offset, p.page_size, payload), attempt, len(body)
            if not retry:
                raise ExtractionError(code, status=status, attempts=attempt)
            if attempt == p.attempts:
                raise ExtractionError('retry_exhausted', status=status, attempts=attempt)
            if retry_after is not None and retry_after > 60:
                raise ExtractionError('retry_after_limit', status=status, attempts=attempt)
            backoff = min(8, 2 ** (attempt - 1) * (1 + self.jitter()))
            await self.wait(max(backoff, retry_after or 0))
        raise AssertionError('unreachable')
