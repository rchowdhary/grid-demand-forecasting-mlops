"""Controlled extraction entrypoints; no implicit network execution or persistence."""
import asyncio
from datetime import datetime, timezone
import json
from urllib.parse import quote, quote_plus
from uuid import uuid4

import httpx

from .eia_http import ENDPOINT, ExtractionError, HttpPolicy, _Session
from .eia_source import ExtractionWindow, adapt_pages, json_bytes
from .provenance import _build_http_candidate, _utc_string, sha256_hex
from .snapshot_store import _screen


async def _extract(window, key, transport, policy, *, live, sleep=asyncio.sleep,
                   monotonic=None, utcnow=None, jitter=None):
    if not isinstance(window, ExtractionWindow) or type(policy) is not HttpPolicy:
        raise ExtractionError('invalid_extraction_input')
    session = _Session(transport, key, policy, live=live, sleep=sleep, monotonic=monotonic, utcnow=utcnow, jitter=jitter)
    failed = None
    try:
        async with asyncio.timeout(policy.deadline):
            start = session.utcnow()
            pages, receipts = [], []
            total, offset = None, 0
            for _ in range(policy.page_limit):
                page, attempts, size = await session.page(window, offset)
                body = page.payload
                if not isinstance(body, dict) or 'error' in body or 'errors' in body:
                    raise ExtractionError('invalid_response_envelope')
                response = body.get('response')
                if not isinstance(response, dict) or 'error' in response or 'errors' in response:
                    raise ExtractionError('invalid_response_object')
                current = response.get('total')
                if type(current) is str and current.isascii() and current.isdecimal() and len(current) <= 10:
                    current = int(current)
                if type(current) is not int or not 0 <= current <= policy.record_limit:
                    raise ExtractionError('record_limit_or_invalid_total')
                if total is None:
                    total = current
                if current != total:
                    raise ExtractionError('reported_total_changed')
                rows = response.get('data')
                if type(rows) is not list or len(rows) != min(policy.page_size, total - offset):
                    raise ExtractionError('pagination_incomplete')
                _screen(rows)
                pages.append(page)
                receipts.append({'offset': offset, 'length': page.length, 'received': len(rows),
                                 'reported_total': total, 'status': 200, 'attempts': attempts,
                                 'decoded_bytes': size, 'records_sha256': sha256_hex(json_bytes(rows))})
                offset += len(rows)
                if offset == total:
                    break
            else:
                raise ExtractionError('page_limit_exhausted')
            adapted = adapt_pages(window, tuple(pages))
            end = session.utcnow()
            receipt = {'kind': 'live_http_retrieval' if live else 'mocked_http_response', 'endpoint': ENDPOINT,
                       'started_at_utc': _utc_string(start), 'completed_at_utc': _utc_string(end),
                       'pages': receipts, 'decoded_bytes_read': session.total_bytes}
            candidate = _build_http_candidate(adapted, extraction_id=str(uuid4()), extracted_at_utc=end, receipt=receipt)
            _screen(json.loads(candidate.manifest_json))
            variants = {value.encode('utf-8') for value in (key, quote(key, safe=''), quote_plus(key, safe=''))}
            if any(variant in artifact for variant in variants for artifact in (candidate.raw_records_json, candidate.canonical_records_json, candidate.manifest_json)):
                raise ExtractionError('credential_in_artifact')
            session.remaining()
            return candidate
    except ExtractionError:
        raise
    except TimeoutError:
        failed = 'deadline_exhausted'
    except Exception:
        failed = 'source_or_provenance_rejected'
    raise ExtractionError(failed)


async def extract_mocked(window, *, api_key, transport, policy=HttpPolicy(),
                         sleep=asyncio.sleep, monotonic=None, utcnow=None, jitter=None):
    """Testing path; only HTTPX MockTransport, no live classification override."""
    if type(transport) is not httpx.MockTransport:
        raise ExtractionError('mock_transport_required')
    return await _extract(window, api_key, transport, policy, live=False, sleep=sleep,
                          monotonic=monotonic, utcnow=utcnow, jitter=jitter)


async def extract_live(window, *, api_key, allow_live=False, policy=HttpPolicy()):
    """Explicitly gated live path, with fixed verified TLS transport.

    No injected transport, clock, sleep, source URL, proxy, or evidence label.
    Runtime authorization flag is a guard, not project deployment authorization.
    """
    if allow_live is not True:
        raise ExtractionError('live_extraction_not_enabled')
    if not isinstance(window, ExtractionWindow) or type(policy) is not HttpPolicy:
        raise ExtractionError('invalid_extraction_input')
    failed = None
    try:
        async with asyncio.timeout(policy.deadline):
            async with httpx.AsyncHTTPTransport(verify=True, trust_env=False, retries=0,
                                                limits=httpx.Limits(max_connections=1, max_keepalive_connections=1)) as transport:
                return await _extract(window, api_key, transport, policy, live=True)
    except ExtractionError:
        raise
    except TimeoutError:
        failed = 'deadline_exhausted'
    except Exception:
        failed = 'live_transport_failed'
    raise ExtractionError(failed)
