"""Synthetic-development metric mechanism; not the WP-03 evaluation worker.

Explicit expected population, single predictor/partition, no I/O or fitting.
Eligibility is supplied, never inferred from target availability or predictions.
"""
from datetime import timedelta
import math
import statistics
from .data_quality_monitoring import exact_fields, finite_number, origin_hour, utc_hour, rows, report_base, positive_demand

_ID=("forecast_partition","origin_utc","horizon","target_period_utc")
_STATES=("SCORABLE","OUTSIDE_BOUNDARY","TARGET_UNAVAILABLE","FEATURE_INELIGIBLE")
# Intentionally synthetic development namespace, not the genuine partition interface.
_MODELS=("synthetic_weekly_naive_v1","synthetic_fixture_v1","synthetic_fixture_v2")


def _identity(row):
    origin=origin_hour(row["origin_utc"]); h=row["horizon"]
    if row["forecast_partition"]!="synthetic" or origin is None or type(h) is not int or not 1<=h<=24:
        raise ValueError("INVALID_FORECAST_IDENTITY")
    target=utc_hour(row["target_period_utc"])
    if target!=origin+timedelta(hours=h):
        raise ValueError("TARGET_MISALIGNED")
    # Protected 2025 dates are deliberately not accepted by this development interface.
    if origin.year==2025 or target.year==2025:
        raise ValueError("PROTECTED_PERIOD_NOT_SUPPORTED")
    return (origin,h),target


def _metrics(errors):
    if not errors:
        return {"scored_count":0,"mae_mwh":None,"rmse_mwh":None,"mean_error_mwh":None}
    try:
        # Scale before squaring to avoid unnecessary overflow.
        scale=max(abs(e) for e in errors)
        mae=statistics.mean(abs(e) for e in errors)
        rmse=scale*math.sqrt(statistics.mean((e/scale)**2 for e in errors)) if scale else 0.0
        me=statistics.mean(errors)
        if not all(math.isfinite(x) for x in (mae,rmse,me)):
            raise OverflowError
    except (ValueError,OverflowError,statistics.StatisticsError):
        raise ValueError("NUMERICAL_RANGE_EXCEEDED") from None
    return {"scored_count":len(errors),"mae_mwh":mae,"rmse_mwh":rmse,"mean_error_mwh":me}


def calculate_forecast_performance(predictions, targets, eligibility, *, model_id):
    if type(model_id) is not str or model_id not in _MODELS:
        raise ValueError("UNSUPPORTED_DEVELOPMENT_PREDICTOR")
    if not all(rows(x) for x in (predictions,targets,eligibility)):
        raise ValueError("INVALID_PERFORMANCE_COLLECTION")
    population={}; allowed_targets=set(); pred={}; obs={}
    for row in eligibility:
        if not exact_fields(row,(*_ID,"eligibility")) or row["eligibility"] not in _STATES:
            raise ValueError("INVALID_ELIGIBILITY_RECORD")
        k,t=_identity(row)
        if k in population:
            raise ValueError("DUPLICATE_ELIGIBILITY_IDENTITY")
        population[k]=(t,row["eligibility"])
        if row["eligibility"]=="SCORABLE":
            allowed_targets.add(t)
    for row in predictions:
        if not exact_fields(row,(*_ID,"model_id","predicted_mwh")) or row["model_id"]!=model_id:
            raise ValueError("INVALID_PREDICTION_RECORD")
        k,t=_identity(row)
        if k in pred:
            raise ValueError("DUPLICATE_PREDICTION_IDENTITY")
        if k not in population or population[k][1]=="FEATURE_INELIGIBLE":
            raise ValueError("UNAUTHORIZED_PREDICTION_IDENTITY")
        pred[k]=finite_number(row["predicted_mwh"])
    for row in targets:
        if not exact_fields(row,("forecast_partition","target_period_utc","target_mwh")) or row["forecast_partition"]!="synthetic":
            raise ValueError("INVALID_TARGET_RECORD")
        t=utc_hour(row["target_period_utc"])
        if t is None or t not in allowed_targets:
            raise ValueError("UNAUTHORIZED_TARGET_IDENTITY")
        if t in obs:
            raise ValueError("DUPLICATE_TARGET_IDENTITY")
        obs[t]=finite_number(row["target_mwh"]) if positive_demand(row["target_mwh"]) else None
    def new_group():
        return {"scheduled":0,"authorized":0,"potentially_scorable":0,"valid_predictions":0,
                "missing_predictions":0,"invalid_predictions":0,"scored":0,"feature_ineligible":0,
                "outside_boundary":0,"target_unavailable_by_policy":0,"missing_target":0,"invalid_target":0,
                "scorable_missing_prediction":0,"scorable_invalid_prediction":0,"unscored_authorized":0}
    counts=new_group(); by={h:new_group() for h in range(1,25)}; errors=[]; herr={h:[] for h in by}
    for k,(t,state) in sorted(population.items()):
        h=k[1]; p=pred.get(k); groups=(counts,by[h])
        def inc(field):
            for g in groups:g[field]+=1
        inc("scheduled")
        if state=="FEATURE_INELIGIBLE":
            inc("feature_ineligible"); continue
        inc("authorized")
        if k not in pred: inc("missing_predictions")
        elif p is None: inc("invalid_predictions")
        else: inc("valid_predictions")
        if state=="OUTSIDE_BOUNDARY":
            inc("outside_boundary")
        elif state=="TARGET_UNAVAILABLE":
            inc("target_unavailable_by_policy")
        else:
            inc("potentially_scorable")
            # Exclusive scoring dispositions, prediction absence/invalidity has precedence.
            if k not in pred: inc("scorable_missing_prediction")
            elif p is None: inc("scorable_invalid_prediction")
            elif t not in obs: inc("missing_target")
            elif obs[t] is None: inc("invalid_target")
            else:
                e=p-obs[t]
                if not math.isfinite(e):raise ValueError("NUMERICAL_RANGE_EXCEEDED")
                errors.append(e);herr[h].append(e);inc("scored");continue
        inc("unscored_authorized")
    def finish(g,es):
        return {"counts":g,"issuance_coverage":g["valid_predictions"]/g["authorized"] if g["authorized"] else None,
                "scoring_coverage":g["scored"]/g["potentially_scorable"] if g["potentially_scorable"] else None,
                "metrics":_metrics(es)}
    r=report_base("MON-07")
    r.update(model_id=model_id,forecast_partition="synthetic",status="UNAVAILABLE" if not errors else "VALID" if counts["scored"]==counts["potentially_scorable"] and counts["valid_predictions"]==counts["authorized"] else "INCOMPLETE",
             diagnostic_codes=sorted([code for condition,code in ((not errors,"NO_SCORED_IDENTITIES"),(counts["valid_predictions"]<counts["authorized"],"ISSUANCE_INCOMPLETE"),(counts["scored"]<counts["potentially_scorable"],"SCORING_INCOMPLETE")) if condition]),
             overall=finish(counts,errors),by_horizon=[{"horizon":h,**finish(by[h],herr[h])} for h in by],
             limitations=r["limitations"]+["SYNTHETIC_DEVELOPMENT_NAMESPACE_ONLY","ELIGIBILITY_SUPPLIED_NOT_INDEPENDENTLY_VERIFIED","NOT_WP03_EVALUATOR"])
    return r
