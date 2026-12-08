"""WP-03.2B.3A: synthetic training/evaluation tests; not run in B.3A."""

from datetime import datetime, timedelta, timezone
from dataclasses import replace

import pytest

from grid_demand.forecasting_adapter import adapt_feature_partition
from grid_demand.forecasting_core import ForecastPrediction, predict_baseline
from grid_demand.forecasting_targets import align_target_evidence
from grid_demand.forecasting_training import (
    MLCandidateSpec, TrainingContractError, proposed_bounded_specs,
    select_initial_training_labels, fit_ml_candidate, predict_ml_candidate,
)
from grid_demand.forecasting_evaluation import (
    EvaluationError, compare_candidate_reports, score_validation_forecasts,
)


def rows(origin, stage):
    def stamp(t): return t.strftime('%Y-%m-%dT%H:%M:%SZ')
    return [dict(
        forecast_partition=stage,origin_utc=stamp(origin), horizon=h,
        target_period_utc=stamp(origin+timedelta(hours=h)),
        lag_48_mwh=1100.+h,lag_168_mwh=1300.+h,
        target_hour_utc=(origin+timedelta(hours=h)).hour,
        target_weekday_utc=(origin+timedelta(hours=h)).weekday(),
        target_month_utc=(origin+timedelta(hours=h)).month,
    ) for h in range(1,25)]


def evidence_rows(origin,stage,unscorable=()):
    def stamp(t): return t.strftime('%Y-%m-%dT%H:%M:%SZ')
    return [dict(
        forecast_partition=stage,origin_utc=stamp(origin),horizon=h,
        target_period_utc=stamp(origin+timedelta(hours=h)),
        potentially_scorable=h not in unscorable,
        target_mwh=(1600.+h) if h not in unscorable else None,
        exclusion_reason=None if h not in unscorable else 'null_measurement',
    ) for h in range(1,25)]


def setup():
    t0=datetime(2023,12,30,tzinfo=timezone.utc)
    t1=datetime(2023,12,31,tzinfo=timezone.utc)
    v=datetime(2024,1,1,tzinfo=timezone.utc)
    train=adapt_feature_partition(rows(t0,'train')+rows(t1,'train'),stage='train')
    val=adapt_feature_partition(rows(v,'validation'),stage='validation')
    trtargets=align_target_evidence(train,evidence_rows(t0,'train',(8,))+evidence_rows(t1,'train'),stage='train')
    valtargets=align_target_evidence(val,evidence_rows(v,'validation',(2,9)),stage='validation')
    return train,trtargets,val,valtargets


def test_fixed_fit_cutoff_excludes_late_training_labels():
    train,trtargets,val,_=setup()
    selected=select_initial_training_labels(train,trtargets,val)
    assert selected.fit_cutoff_utc == datetime(2023,12,31,tzinfo=timezone.utc)
    assert selected.total_training_rows == 48
    assert selected.excluded_nonscorable == 1
    assert selected.excluded_late_labels == 24
    assert len(selected.X)==len(selected.y)==23
    assert all(len(row)==7 for row in selected.X)


def test_training_targets_must_align_exactly_and_no_val_targets_ingested():
    train,trtargets,val,valtargets=setup()
    with pytest.raises(TrainingContractError,match='identity'):
        select_initial_training_labels(train,tuple(reversed(trtargets)),val)
    with pytest.raises(TrainingContractError,match='length'):
        select_initial_training_labels(train,trtargets[:-1],val)
    with pytest.raises(TrainingContractError,match='identity'):
        select_initial_training_labels(train,valtargets*2,val)


def test_all_24_validation_forecasts_retained_when_targets_not_scorable():
    _,_,val,vt=setup()
    predictions=predict_baseline(val[0].batch,lag_hours=168)
    report=score_validation_forecasts(val,predictions,vt,scheduled_origins=2)
    assert len(predictions)==report.prediction_rows==24
    assert report.forecast_origins==1
    assert report.scorable_rows==22
    assert report.nonscorable_rows==2
    assert report.scoring_coverage==22/24
    assert report.issuance_coverage==0.5
    assert report.overall.mae==300.0
    assert report.overall.rmse==300.0
    assert dict(report.by_horizon)[2].count==0
    assert dict(report.by_horizon)[9].mae is None
    assert len(report.by_horizon)==24 and len(report.by_target_month)==12


def test_nonphysical_prediction_is_rejected_without_dropping_or_clipping():
    _,_,val,vt=setup()
    forecasts=list(predict_baseline(val[0].batch,lag_hours=168))
    forecasts[0]=ForecastPrediction(forecasts[0].origin_utc,1,-10.)
    with pytest.raises(EvaluationError,match='nonphysical'):
        score_validation_forecasts(val,forecasts,vt)


def test_forecast_count_and_alignment_must_match_full_schedule():
    _,_,val,vt=setup()
    forecasts=predict_baseline(val[0].batch,lag_hours=168)
    with pytest.raises(EvaluationError,match='every feature key'):
        score_validation_forecasts(val,forecasts[:-1],vt)
    with pytest.raises(EvaluationError,match='schedule'):
        score_validation_forecasts(val,(forecasts[1],forecasts[0],*forecasts[2:]),vt)
    with pytest.raises(EvaluationError,match='every feature key'):
        score_validation_forecasts(val,forecasts,vt[:-1])


def test_scoring_mask_digest_same_across_candidates_and_reject_mismatch():
    _,_,val,vt=setup()
    a=score_validation_forecasts(val,predict_baseline(val[0].batch,lag_hours=168),vt)
    b=score_validation_forecasts(val,predict_baseline(val[0].batch,lag_hours=48),vt)
    ranking=compare_candidate_reports({'B0':a,'B1':b})
    assert ranking[0][0]=='B0' and ranking[1][0]=='B1'
    assert a.scoring_key_sha256==b.scoring_key_sha256
    assert a.scoring_evidence_sha256==b.scoring_evidence_sha256
    with pytest.raises(EvaluationError,match='scoring sets differ'):
        compare_candidate_reports({'B0':a,'tampered':replace(b,scoring_key_sha256='0'*64)})


def test_changing_scoring_outcomes_cannot_change_predictions():
    _,_,val,vt=setup()
    predictions=predict_baseline(val[0].batch,lag_hours=168)
    changed=tuple(replace(t,target_mwh=(t.target_mwh+100 if t.target_mwh is not None else None)) for t in vt)
    original_report=score_validation_forecasts(val,predictions,vt)
    changed_report=score_validation_forecasts(val,predictions,changed)
    assert original_report.overall.mae != changed_report.overall.mae
    assert original_report.scoring_key_sha256 == changed_report.scoring_key_sha256
    assert original_report.scoring_evidence_sha256 != changed_report.scoring_evidence_sha256
    with pytest.raises(EvaluationError,match='scoring sets differ'):
        compare_candidate_reports({'B0':original_report,'tampered':changed_report})
    assert predictions==predict_baseline(val[0].batch,lag_hours=168)


def test_predeclared_grid_is_bounded_and_stable():
    specs=proposed_bounded_specs()
    assert len(specs)==7
    assert sum(s.family=='ridge' for s in specs)==3
    assert sum(s.family=='hgb' for s in specs)==4
    assert len({s.identifier for s in specs})==7
    with pytest.raises(TrainingContractError):
        MLCandidateSpec('unsafe','unknown')


def test_ridge_fits_only_selected_synthetic_rows():
    train,targets,val,_=setup()
    selection=select_initial_training_labels(train,targets,val)
    spec=MLCandidateSpec('synthetic_ridge','ridge',alpha=1.)
    fitted=fit_ml_candidate(selection,spec)  # synthetic ONLY, later authorized test
    assert fitted.fit_rows==23
    preds=predict_ml_candidate(fitted,val)
    assert len(preds)==24 and all(p.predicted_mwh>0 for p in preds)


def test_hist_boosting_fits_synthetic_rows_without_internal_early_stopping():
    train,targets,val,_=setup()
    selection=select_initial_training_labels(train,targets,val)
    spec=MLCandidateSpec('synthetic_hgb','hgb',max_iter=10,learning_rate=.05,max_leaf_nodes=3)
    fitted=fit_ml_candidate(selection,spec)  # synthetic ONLY, later authorized test
    assert fitted.estimator.early_stopping is False
    assert len(predict_ml_candidate(fitted,val))==24


def test_cutoff_uses_first_scheduled_origin_even_if_first_eligible_is_later():
    t=datetime(2023,12,31,tzinfo=timezone.utc)
    v=datetime(2024,1,3,tzinfo=timezone.utc)
    train=adapt_feature_partition(rows(t,'train'),stage='train')
    val=adapt_feature_partition(rows(v,'validation'),stage='validation')
    evidence=align_target_evidence(train,evidence_rows(t,'train'),stage='train')
    # None of Dec 31's 24 target labels are known by Dec 31 00:00 UTC.
    with pytest.raises(TrainingContractError,match='empty'):
        select_initial_training_labels(train,evidence,val)
