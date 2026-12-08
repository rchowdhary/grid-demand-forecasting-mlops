"""Synthetic observations only; never reads data or model artifacts."""
from datetime import datetime, timedelta, timezone
from .pipeline_contract import ORIGIN


def make_request():
    origin = datetime(2028, 2, 29, tzinfo=timezone.utc)
    rows = []
    for lag, base in ((48, 20000), (168, 10000)):
        for horizon in range(1, 25):
            hour = origin + timedelta(hours=horizon - lag)
            rows.append({"period_utc": hour.strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "demand_mwh": base + horizon})
    rows.sort(key=lambda row: row["period_utc"])
    return {"origin_utc": ORIGIN, "observations": rows}
