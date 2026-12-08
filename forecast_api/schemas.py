"""Response typing and explicit request documentation for the bounded JSON parser."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

TIMESTAMP_PATTERN = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:00:00Z$"
REQUEST_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["origin_utc", "observations"],
    "properties": {
        "origin_utc": {"type": "string", "pattern": TIMESTAMP_PATTERN,
                       "description": "Canonical midnight UTC; synthetic fixtures only."},
        "observations": {
            "type": "array", "minItems": 48, "maxItems": 48,
            "items": {"type": "object", "additionalProperties": False,
                      "required": ["period_utc", "demand_mwh"],
                      "properties": {"period_utc": {"type": "string", "pattern": TIMESTAMP_PATTERN},
                                     "demand_mwh": {"type": "number", "exclusiveMinimum": 0}}},
        },
    },
}


class Prediction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    horizon: int = Field(ge=1, le=24)
    target_period_utc: str
    predicted_mwh: FiniteFloat


class ForecastResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["v1"]
    region: Literal["PJM"]
    measurement_type: Literal["D"]
    unit: Literal["MWh"]
    origin_utc: str
    source_cutoff_utc: str
    model_id: Literal["synthetic_weekly_naive_v1"]
    execution_mode: Literal["synthetic"]
    forecasts: list[Prediction] = Field(min_length=24, max_length=24)
