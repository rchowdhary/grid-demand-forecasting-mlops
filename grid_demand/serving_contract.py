"""Strict transport-independent serving request validation; no data access."""
from dataclasses import dataclass
from datetime import datetime, timezone
from math import isfinite
import re


class RequestError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def utc_hour(value: object) -> datetime:
    if type(value) is not str or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:00:00Z", value
    ):
        raise RequestError("INVALID_TIMESTAMP", "Expected canonical UTC hour-ending timestamp.")
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        raise RequestError("INVALID_TIMESTAMP", "Invalid UTC timestamp.") from None


def stamp(value: datetime) -> str:
    return value.isoformat(timespec="seconds").replace("+00:00", "Z")


def demand(value: object) -> float:
    if type(value) not in (int, float):
        raise RequestError("INVALID_DEMAND", "Demand must be a positive finite JSON number.")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise RequestError("INVALID_DEMAND", "Demand must be a positive finite JSON number.") from None
    if not isfinite(number) or number <= 0:
        raise RequestError("INVALID_DEMAND", "Demand must be a positive finite JSON number.")
    return number


@dataclass(frozen=True)
class Observation:
    period_utc: datetime
    demand_mwh: float


@dataclass(frozen=True)
class ForecastRequest:
    origin_utc: datetime
    observations: tuple[Observation, ...]


def parse_request(raw: object) -> ForecastRequest:
    if type(raw) is not dict or set(raw) != {"origin_utc", "observations"}:
        raise RequestError("INVALID_REQUEST_FIELDS", "Expected only origin_utc and observations.")
    origin = utc_hour(raw["origin_utc"])
    if origin.hour != 0:
        raise RequestError("INVALID_ORIGIN", "Forecast origin must be midnight UTC.")
    observations = raw["observations"]
    if type(observations) is not list:
        raise RequestError("INVALID_OBSERVATIONS", "Observations must be an array.")
    if len(observations) < 48:
        raise RequestError("MISSING_REQUIRED_OBSERVATION", "Exactly 48 required observations must be supplied.")
    if len(observations) > 48:
        raise RequestError("UNEXPECTED_OBSERVATION", "Exactly 48 required observations must be supplied.")
    parsed = []
    seen = set()
    for row in observations:
        if type(row) is not dict or set(row) != {"period_utc", "demand_mwh"}:
            raise RequestError("INVALID_OBSERVATION_FIELDS", "Expected only period_utc and demand_mwh.")
        period = utc_hour(row["period_utc"])
        if period in seen:
            raise RequestError("DUPLICATE_OBSERVATION", "Observation timestamps must be unique.")
        seen.add(period)
        parsed.append(Observation(period, demand(row["demand_mwh"])))
    return ForecastRequest(origin, tuple(parsed))
