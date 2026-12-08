from datetime import datetime, timedelta, timezone
import json
import pytest

from grid_demand.contracts import IssueCode
from grid_demand.eia_source import (ExtractionWindow, SuppliedPage, SourceResponseError,
                                    adapt_pages, map_record)
from grid_demand.forecast_contract import build_forecast_plan
from grid_demand.eligibility import assess_forecast_origin

START = datetime(2024, 3, 10, 7, tzinfo=timezone.utc)


def row(hour=START, value='12345', **extra):
    return {'period': hour.isoformat()[:13], 'respondent': 'PJM', 'type': 'D',
            'value-units': 'megawatthours', 'value': value, **extra}


def page(rows, *, total=None, offset=0, length=168, **extra):
    return SuppliedPage(offset, length, {'response': {'total': str(len(rows) if total is None else total),
                                                     'data': rows}, **extra})


def adapt(rows, hours=1):
    return adapt_pages(ExtractionWindow(START, START + timedelta(hours=hours)), [page(rows)])


def test_mapping_and_hour_ending():
    result = adapt([row()])
    assert result.canonical_records == ({'period_utc': START, 'respondent': 'PJM',
            'measurement_type': 'D', 'units': 'megawatthours', 'demand_mwh': 12345},)
    assert result.report.valid_hours == (START,)
    assert result.window.request_parameters()['end'] == '2024-03-10T07'


@pytest.mark.parametrize('value,code', [(None, IssueCode.NULL_MEASUREMENT),
    ('bad', IssueCode.NONNUMERIC_MEASUREMENT), (True, IssueCode.NONNUMERIC_MEASUREMENT),
    ('NaN', IssueCode.NONFINITE_MEASUREMENT), ('-inf', IssueCode.NONFINITE_MEASUREMENT),
    ('1e999', IssueCode.NONFINITE_MEASUREMENT), ('0', IssueCode.NONPOSITIVE_MEASUREMENT),
    ('-5', IssueCode.NONPOSITIVE_MEASUREMENT), ({}, IssueCode.NONNUMERIC_MEASUREMENT)])
def test_value_classification(value, code):
    result = adapt([row(value=value)])
    assert [i.code for i in result.report.issues] == [code]
    assert json.loads(result.raw_records_json)[0]['value'] == value


@pytest.mark.parametrize('value,expected', [('1.25', 1.25), ('1e2', 100.0),
    ('9007199254740993', 9007199254740993), (123, 123), (1.5, 1.5)])
def test_numeric_mapping(value, expected):
    assert adapt([row(value=value)]).canonical_records[0]['demand_mwh'] == expected


def test_missing_field_not_null():
    r = row(); del r['value']
    result = adapt([r])
    assert result.report.issues[0].code == IssueCode.MISSING_MEASUREMENT_FIELD
    assert 'demand_mwh' not in result.canonical_records[0]


@pytest.mark.parametrize('value', ['2024-02-30T12', '2024-03-10T24', '2024-03-10T07Z',
                                  '2024-03-10T07:00', '2024-3-10T07', None])
def test_invalid_period(value):
    result = adapt([row(period=value)])
    assert {i.code for i in result.report.issues} == {IssueCode.INVALID_TIMESTAMP, IssueCode.MISSING_TIMESTAMP}


@pytest.mark.parametrize('field,value', [('respondent', 'OTHER'), ('type', 'X'), ('value-units', 'MW')])
def test_metadata(field, value):
    assert adapt([row(**{field:value})]).report.issues[0].code == IssueCode.METADATA_MISMATCH


def test_non_mapping_and_outside_window():
    result = adapt([False, row(START + timedelta(hours=1))])
    assert {i.code for i in result.report.issues} == {IssueCode.INVALID_RECORD, IssueCode.OUT_OF_WINDOW, IssueCode.MISSING_TIMESTAMP}


@pytest.mark.parametrize('second,code', [('12345', IssueCode.DUPLICATE_IDENTICAL), ('5', IssueCode.DUPLICATE_CONFLICTING)])
def test_cross_page_duplicate(second,code):
    w = ExtractionWindow(START, START + timedelta(hours=1))
    result = adapt_pages(w, [page([row()], total=2, length=1), page([row(value=second)], total=2, offset=1, length=1)])
    assert result.report.issues[0].code == code
    assert len(result.canonical_records) == 2


def test_null_interval_and_missing_distinct():
    result = adapt([row(START + timedelta(hours=i), None) for i in range(22)], 23)
    assert result.report.null_intervals[0].hour_count == 22
    assert result.report.missing_hours == (START + timedelta(hours=22),)


def test_complete_pagination():
    w = ExtractionWindow(START, START + timedelta(hours=2))
    result = adapt_pages(w, [page([row()], total=2, length=1),
                      page([row(START + timedelta(hours=1))], total=2, offset=1, length=1)])
    assert result.report.expected_hours == len(result.report.valid_hours) == 2
    assert result.page_ranges == ((0,1,1), (1,1,1))


@pytest.mark.parametrize('pages', [[], [page([], total=1)], [page([row()], total=2, length=1)],
    [page([row()], offset=1)], [page([row()], length=0)],
    [page([row()], total=2, length=1), page([row()], total=3, offset=1, length=1)],
    [page([row()]), page([], offset=1)], [SuppliedPage(0,1,{'error':'secret'})],
    [SuppliedPage(0,1,{'response':{'total':True,'data':[]}})],
    [SuppliedPage(0,1,{'response':{'total':'5001','data':[]}})],
    [page([row(START+timedelta(hours=1)),row()])], [page([row(value=float('nan'))])],
    [page([row()], apiVersion='secret')]])
def test_incomplete_or_unsafe_pages(pages):
    with pytest.raises(SourceResponseError):
        adapt_pages(ExtractionWindow(START, START + timedelta(hours=2)), pages)


@pytest.mark.parametrize('start,end', [(START,START), (START,START+timedelta(days=8)),
    (START.replace(tzinfo=None),START+timedelta(hours=1)), (START,START+timedelta(minutes=30))])
def test_window_bounds(start,end):
    with pytest.raises(ValueError):
        ExtractionWindow(start,end)


def test_empty_response_is_gap_not_paging_failure():
    assert adapt([]).report.missing_hours == (START,)


def test_raw_and_canonical_detached():
    r = row(); result = adapt([r]); r['value'] = '0'
    result.canonical_records[0]['demand_mwh'] = 0
    assert result.canonical_records[0]['demand_mwh'] == 12345
    assert json.loads(result.raw_records_json)[0]['value'] == '12345'


def test_eligibility_compatible_with_cutoff_and_lags():
    origin = datetime(2024,3,18,tzinfo=timezone.utc)
    plan = build_forecast_plan(origin, lag_hours=(48,))
    start = origin - timedelta(hours=47)
    r = [row(start+timedelta(hours=i)) for i in range(24)]
    features = adapt_pages(ExtractionWindow(start,start+timedelta(hours=24)), [page(r)])
    targets = adapt_pages(ExtractionWindow(origin+timedelta(hours=1),origin+timedelta(hours=25)),
                          [page([row(origin+timedelta(hours=i), None if i==1 else '10') for i in range(1,25)])])
    result = assess_forecast_origin(plan, feature_report=features.report, target_report=targets.report)
    assert result.issuance_eligible and len(result.potentially_scorable_target_hours)==23
    assert max(f.source_hour_utc for f in plan.required_features)==plan.source_cutoff_utc
