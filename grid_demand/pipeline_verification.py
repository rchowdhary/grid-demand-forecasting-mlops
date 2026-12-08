"""Independent oracle for one fixed synthetic fixture; no serving imports."""
import math
from .pipeline_contract import PipelineError


def require(ok):
    if not ok:
        raise PipelineError("VERIFICATION_FAILED")


def verify(request, forecast):
    # Explicit calendar oracle for the fixed leap-day fixture. No scheduler,
    # feature generation, prediction or fixture-generation functions reused.
    expected_obs = {}
    for day, next_day, base in (("2028-02-22", "2028-02-23", 10000),
                                ("2028-02-27", "2028-02-28", 20000)):
        for h in range(1, 25):
            key = f"{day}T{h:02d}:00:00Z" if h < 24 else f"{next_day}T00:00:00Z"
            expected_obs[key] = base + h
    require(type(request) is dict and set(request) == {"origin_utc", "observations"})
    require(request["origin_utc"] == "2028-02-29T00:00:00Z")
    rows = request["observations"]
    require(type(rows) is list and len(rows) == 48)
    for row, (key, value) in zip(rows, sorted(expected_obs.items()), strict=True):
        require(type(row) is dict and set(row) == {"period_utc", "demand_mwh"})
        require(row["period_utc"] == key and type(row["demand_mwh"]) is int and row["demand_mwh"] == value)
    meta = {"schema_version": "v1", "region": "PJM", "measurement_type": "D",
            "unit": "MWh", "origin_utc": "2028-02-29T00:00:00Z",
            "source_cutoff_utc": "2028-02-28T00:00:00Z",
            "model_id": "synthetic_weekly_naive_v1", "execution_mode": "synthetic"}
    require(type(forecast) is dict and set(forecast) == set(meta) | {"forecasts"})
    require(all(forecast[k] == v for k, v in meta.items()))
    rows = forecast["forecasts"]
    require(type(rows) is list and len(rows) == 24)
    for h, row in enumerate(rows, 1):
        target = f"2028-02-29T{h:02d}:00:00Z" if h < 24 else "2028-03-01T00:00:00Z"
        require(type(row) is dict and set(row) == {"horizon", "target_period_utc", "predicted_mwh"})
        require(type(row["horizon"]) is int and row["horizon"] == h and row["target_period_utc"] == target)
        value = row["predicted_mwh"]
        require(type(value) in (int, float) and value == 10000 + h and math.isfinite(value) and value > 0)
    return {"schema_version": "v1", "status": "PASS", "observations_verified": 48,
            "horizons_verified": 24, "oracle_id": "fixed_calendar_weekly_naive_v1"}
