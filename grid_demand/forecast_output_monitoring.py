"""Diagnostic inspection of the documented v1 synthetic forecast response."""
from datetime import timedelta
from .data_quality_monitoring import exact_fields, finite_number, origin_hour, utc_hour, report_base, inspect_input_quality

_METADATA = {"schema_version":"v1", "region":"PJM", "measurement_type":"D", "unit":"MWh",
             "model_id":"synthetic_weekly_naive_v1", "execution_mode":"synthetic"}


def inspect_forecast_output(request, forecast):
    r = report_base("MON-05")
    codes = set()
    r.update(expected_horizons=24, supplied_rows=None, present_horizons=None,
             valid_horizons=None, missing_horizons=None, duplicate_horizons=None,
             invalid_horizon_rows=None, invalid_prediction_rows=None, misaligned_target_rows=None,
             malformed_rows=None, horizon_completeness=None, valid_horizon_coverage=None,
             ordered=None, metadata_valid=None)
    if not inspect_input_quality(request)["origin_eligible"]:
        codes.add("INVALID_REFERENCE_REQUEST")
    else:
        origin = origin_hour(request["origin_utc"])
        if not exact_fields(forecast, (*_METADATA, "origin_utc", "source_cutoff_utc", "forecasts")):
            codes.add("INVALID_FORECAST_FIELDS")
        else:
            metadata_valid = (all(type(forecast[k]) is str and forecast[k] == v for k,v in _METADATA.items())
                              and utc_hour(forecast["origin_utc"]) == origin
                              and utc_hour(forecast["source_cutoff_utc"]) == origin-timedelta(hours=24))
            r["metadata_valid"] = metadata_valid
            if not metadata_valid:
                codes.add("INVALID_FORECAST_METADATA")
            fs = forecast["forecasts"]
            if type(fs) is not list or len(fs)>256:
                codes.add("INVALID_FORECAST_COLLECTION")
            else:
                seen, good, order = {}, set(), []
                malformed = invalid_h = invalid_p = mismatch = 0
                for row in fs:
                    shape_ok = exact_fields(row,("horizon","target_period_utc","predicted_mwh"))
                    malformed += not shape_ok
                    if type(row) is not dict:
                        continue
                    h = row.get("horizon")
                    p = finite_number(row.get("predicted_mwh"))
                    invalid_p += p is None
                    if type(h) is not int or not 1 <= h <= 24:
                        invalid_h += 1
                        continue
                    seen[h] = seen.get(h,0)+1
                    order.append(h)
                    aligned = utc_hour(row.get("target_period_utc")) == origin+timedelta(hours=h)
                    mismatch += not aligned
                    if shape_ok and aligned and p is not None:
                        good.add(h)
                valid = {h for h in good if seen[h]==1}
                duplicates = sum(n>1 for n in seen.values())
                missing = 24-len(seen)
                ordered = order == list(range(1,25)) and len(fs)==24
                for count,code in ((malformed,"INVALID_FORECAST_ROW"),(invalid_h,"INVALID_HORIZON"),
                                   (invalid_p,"INVALID_PREDICTION"),(mismatch,"TARGET_MISALIGNED"),
                                   (duplicates,"DUPLICATE_HORIZON"),(missing,"MISSING_HORIZON"),
                                   (not ordered,"INVALID_HORIZON_ORDER")):
                    if count:
                        codes.add(code)
                r.update(supplied_rows=len(fs), present_horizons=len(seen), valid_horizons=len(valid),
                         missing_horizons=missing, duplicate_horizons=duplicates, invalid_horizon_rows=invalid_h,
                         invalid_prediction_rows=invalid_p, misaligned_target_rows=mismatch, malformed_rows=malformed,
                         horizon_completeness=len(seen)/24, valid_horizon_coverage=len(valid)/24, ordered=ordered)
    r.update(status="VALID" if not codes else "INVALID", diagnostic_codes=sorted(codes))
    return r
