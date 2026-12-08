"""Descriptive comparisons only; no drift alerts or data access."""
import math
import statistics
from .data_quality_monitoring import exact_fields, finite_number, rows, utc_hour, report_base

_FIELDS = ("region","unit","measurement_type","feature","frequency","hour_of_day","season","window_start_utc","window_end_utc")
_FEATURES = ("demand_mwh","lag_48_mwh","lag_168_mwh","predicted_mwh")
_STATS = ("mean","population_stddev","minimum","q25","median","q75","maximum")


def _metadata(m):
    if not exact_fields(m,_FIELDS):
        raise ValueError("INVALID_DISTRIBUTION_METADATA")
    if (any(type(m[k]) is not str for k in _FIELDS if k != "hour_of_day")
        or m["region"] != "PJM" or m["unit"] != "MWh" or m["measurement_type"] != "D"
        or m["frequency"] != "hourly" or type(m["feature"]) is not str or m["feature"] not in _FEATURES
        or m["season"] not in ("ALL","DJF","MAM","JJA","SON")
        or (m["hour_of_day"] is not None and (type(m["hour_of_day"]) is not int or not 0<=m["hour_of_day"]<=23))):
        raise ValueError("INVALID_DISTRIBUTION_METADATA")
    start,end=utc_hour(m["window_start_utc"]),utc_hour(m["window_end_utc"])
    if start is None or end is None or start>=end:
        raise ValueError("INVALID_DISTRIBUTION_WINDOW")
    return dict(m)


def _quantile(xs,p):
    index=(len(xs)-1)*p
    lo=int(index)
    f=index-lo
    return xs[lo] if f==0 else xs[lo]*(1-f)+xs[lo+1]*f


def summarize_distribution(values, metadata):
    m=_metadata(metadata)
    if not rows(values):
        raise ValueError("INVALID_DISTRIBUTION_COLLECTION")
    xs=[finite_number(x) for x in values]
    if any(x is None for x in xs):
        raise ValueError("INVALID_DISTRIBUTION_VALUE")
    if m["feature"] != "predicted_mwh" and any(x<=0 for x in xs):
        raise ValueError("INVALID_DISTRIBUTION_VALUE")
    r=report_base("MON-06")
    r.update(metadata=m,count=len(xs),status="UNAVAILABLE" if not xs else "VALID",
             diagnostic_codes=["EMPTY_POPULATION"] if not xs else [], statistics=dict.fromkeys(_STATS),
             quantile_method="LINEAR_N_MINUS_ONE", dispersion="POPULATION",
             limitations=r["limitations"]+["SAMPLING_AND_WINDOW_MEMBERSHIP_NOT_VERIFIED","NO_OPERATIONAL_DRIFT_THRESHOLD"])
    if not xs:
        return r
    xs.sort()
    try:
        vals=(statistics.mean(xs),statistics.pstdev(xs),xs[0],_quantile(xs,.25),_quantile(xs,.5),_quantile(xs,.75),xs[-1])
        if not all(math.isfinite(x) for x in vals):
            raise OverflowError
    except (OverflowError,ValueError,statistics.StatisticsError):
        raise ValueError("NUMERICAL_RANGE_EXCEEDED") from None
    r["statistics"]=dict(zip(_STATS,vals))
    return r


def _validated_summary(s):
    # Accept only the report shape produced by this module, not a provenance assertion.
    if type(s) is not dict or s.get("report_type")!="MON-06" or s.get("schema_version")!="v1" or s.get("input_provenance")!="UNVERIFIED":
        raise ValueError("INVALID_DISTRIBUTION_SUMMARY")
    m=_metadata(s.get("metadata")); n=s.get("count"); st=s.get("statistics")
    if (type(n) is not int or not 0<=n<=100000 or not exact_fields(st,_STATS)
        or s.get("quantile_method")!="LINEAR_N_MINUS_ONE" or s.get("dispersion")!="POPULATION"
        or s.get("status") != ("VALID" if n else "UNAVAILABLE")):
        raise ValueError("INVALID_DISTRIBUTION_SUMMARY")
    if not n:
        if any(x is not None for x in st.values()):
            raise ValueError("INVALID_DISTRIBUTION_SUMMARY")
    else:
        if any(finite_number(x) is None for x in st.values()):
            raise ValueError("INVALID_DISTRIBUTION_SUMMARY")
        if not (st["minimum"]<=st["q25"]<=st["median"]<=st["q75"]<=st["maximum"] and st["minimum"]<=st["mean"]<=st["maximum"] and st["population_stddev"]>=0):
            raise ValueError("INVALID_DISTRIBUTION_SUMMARY")
    return m,n,{k:float(v) for k,v in st.items()} if n else dict(st)


def compare_distributions(reference, comparison):
    a,na,sa=_validated_summary(reference); b,nb,sb=_validated_summary(comparison)
    if any(a[k]!=b[k] for k in _FIELDS if k not in ("window_start_utc","window_end_utc")):
        raise ValueError("INCOMPATIBLE_DISTRIBUTION_METADATA")
    r=report_base("MON-06-COMPARISON")
    r.update(reference_metadata=a,comparison_metadata=b,reference_count=na,comparison_count=nb,
             status="VALID" if na and nb else "UNAVAILABLE", diagnostic_codes=[] if na and nb else ["EMPTY_POPULATION"],
             changes=dict.fromkeys(_STATS),relative_mean_change=None,
             limitations=r["limitations"]+["DESCRIPTIVE_ONLY","SAMPLING_AND_WINDOW_MEMBERSHIP_NOT_VERIFIED","SUMMARY_VALUES_NOT_INDEPENDENTLY_RECOMPUTED","NO_OPERATIONAL_DRIFT_THRESHOLD"])
    if na and nb:
        r["changes"]={k:sb[k]-sa[k] for k in _STATS}
        if sa["mean"]!=0:
            r["relative_mean_change"]=r["changes"]["mean"]/abs(sa["mean"])
        if any(not math.isfinite(x) for x in r["changes"].values()) or (r["relative_mean_change"] is not None and not math.isfinite(r["relative_mean_change"])):
            raise ValueError("NUMERICAL_RANGE_EXCEEDED")
    return r
