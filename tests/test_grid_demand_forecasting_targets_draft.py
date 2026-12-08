"""WP-03.2B.3A: synthetic target-evidence adapter tests; not executed in B.3A."""

from datetime import datetime, timedelta, timezone
import json

import pytest

from grid_demand.forecasting_adapter import adapt_feature_partition
from grid_demand.forecasting_targets import (
    TargetEvidenceError, adapt_target_record, align_target_evidence,
    align_canonical_target_lines, decode_canonical_target_line,
)


def feature_rows(origin, stage):
    return [dict(
        forecast_partition=stage,
        origin_utc=origin.strftime('%Y-%m-%dT%H:%M:%SZ'),
        horizon=h,
        target_period_utc=(origin+timedelta(hours=h)).strftime('%Y-%m-%dT%H:%M:%SZ'),
        lag_48_mwh=1000.0+h, lag_168_mwh=1300.0+h,
        target_hour_utc=(origin+timedelta(hours=h)).hour,
        target_weekday_utc=(origin+timedelta(hours=h)).weekday(),
        target_month_utc=(origin+timedelta(hours=h)).month,
    ) for h in range(1, 25)]


def target_rows(origin, stage, nonscorable=()):
    result = []
    for h in range(1, 25):
        not_scored = h in nonscorable
        result.append(dict(
            forecast_partition=stage,
            origin_utc=origin.strftime('%Y-%m-%dT%H:%M:%SZ'),
            horizon=h,
            target_period_utc=(origin+timedelta(hours=h)).strftime('%Y-%m-%dT%H:%M:%SZ'),
            potentially_scorable=not not_scored,
            target_mwh=None if not_scored else 1600.0+h,
            exclusion_reason='null_measurement' if not_scored else None,
        ))
    return result


def canon(row):
    return json.dumps(row, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                      allow_nan=False).encode('ascii')+b'\n'


def test_target_record_scoring_separated_from_feature_input():
    origin = datetime(2024, 6, 1, tzinfo=timezone.utc)
    target = adapt_target_record(target_rows(origin, 'validation')[0], stage='validation')
    assert target.target_mwh == 1601.0
    assert not hasattr(target, 'lag_48_mwh')
    assert not hasattr(target, 'lag_168_mwh')


def test_target_canonical_byte_roundtrip():
    origin = datetime(2024, 6, 1, tzinfo=timezone.utc)
    raw = target_rows(origin, 'validation')[0]
    assert decode_canonical_target_line(canon(raw)) == raw


@pytest.mark.parametrize('bad', [b'{}', b'{}\r\n', b'{ }\n', b'[]\n', b'{"x":NaN}\n', b'\n'])
def test_noncanonical_target_line_rejected(bad):
    with pytest.raises(TargetEvidenceError):
        decode_canonical_target_line(bad)


def test_duplicate_json_keys_rejected():
    with pytest.raises(TargetEvidenceError):
        decode_canonical_target_line(b'{"horizon":1,"horizon":2}\n')


@pytest.mark.parametrize('bad_value', [True, '1200', 0, -1, float('nan'), float('inf')])
def test_bad_scorable_target_rejected(bad_value):
    origin = datetime(2024, 6, 1, tzinfo=timezone.utc)
    row = target_rows(origin, 'validation')[0]
    row['target_mwh'] = bad_value
    with pytest.raises(TargetEvidenceError):
        adapt_target_record(row, stage='validation')


def test_unscorable_never_fabricates_a_target():
    origin = datetime(2024, 6, 1, tzinfo=timezone.utc)
    row = target_rows(origin, 'validation', (1,))[0]
    assert adapt_target_record(row, stage='validation').target_mwh is None
    row['target_mwh'] = 0
    with pytest.raises(TargetEvidenceError):
        adapt_target_record(row, stage='validation')


def test_unscorable_without_reason_fails_closed():
    origin = datetime(2024, 6, 1, tzinfo=timezone.utc)
    row = target_rows(origin, 'validation', (1,))[0]
    row['exclusion_reason'] = None
    with pytest.raises(TargetEvidenceError):
        adapt_target_record(row, stage='validation')


def test_prohibited_or_unexpected_schema_rejected():
    origin = datetime(2024, 6, 1, tzinfo=timezone.utc)
    row = target_rows(origin, 'validation')[0]
    with pytest.raises(TargetEvidenceError):
        adapt_target_record({**row, 'lineage': 'secret'}, stage='validation')
    with pytest.raises(TargetEvidenceError):
        adapt_target_record({k: v for k,v in row.items() if k!='exclusion_reason'},stage='validation')


def test_target_evidence_restricts_heldout_and_invalid_timestamp():
    origin = datetime(2024, 6, 1, tzinfo=timezone.utc)
    row = target_rows(origin, 'validation')[0]
    with pytest.raises(TargetEvidenceError):
        adapt_target_record(row, stage='test')
    with pytest.raises(TargetEvidenceError):
        adapt_target_record({**row,'target_period_utc':'2024-06-01T12:00:00Z'}, stage='validation')


def test_keyed_join_ignores_target_order_and_retains_masks():
    origin = datetime(2024, 6, 1, tzinfo=timezone.utc)
    features = adapt_feature_partition(feature_rows(origin, 'validation'), stage='validation')
    targets = target_rows(origin, 'validation', (3, 17))
    joined = align_target_evidence(features, reversed(targets), stage='validation')
    assert len(joined) == 24
    assert [t.identity.horizon for t in joined] == list(range(1,25))
    assert joined[2].target_mwh is None
    assert joined[16].exclusion_reason == 'null_measurement'
    assert align_canonical_target_lines(features, map(canon, targets),stage='validation') == joined


def test_keyed_join_rejects_missing_duplicate_and_extra_records():
    origin = datetime(2024, 6, 1, tzinfo=timezone.utc)
    features = adapt_feature_partition(feature_rows(origin,'validation'), stage='validation')
    targets = target_rows(origin,'validation')
    with pytest.raises(TargetEvidenceError,match='missing'):
        align_target_evidence(features, targets[:-1],stage='validation')
    with pytest.raises(TargetEvidenceError,match='duplicate'):
        align_target_evidence(features, targets+[targets[0]],stage='validation')
    extra = dict(targets[0]); extra['origin_utc']='2024-06-02T00:00:00Z'
    extra['target_period_utc']='2024-06-02T01:00:00Z'
    with pytest.raises(TargetEvidenceError,match='unexpected'):
        align_target_evidence(features, targets+[extra],stage='validation')
