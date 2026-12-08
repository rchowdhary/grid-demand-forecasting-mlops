"""Local synthetic demonstration only. No genuine model or data access."""
import json
import logging
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect

from grid_demand.serving_contract import RequestError
from grid_demand.serving_predictor import (
    MODEL_ID, EXECUTION_MODE, SyntheticWeeklyNaive, ForecastPredictor, forecast,
)
from .schemas import ForecastResponse, REQUEST_SCHEMA

MAX_BODY_BYTES = 16_384
logger = logging.getLogger(__name__)


class TransportError(ValueError):
    def __init__(self, status: int, code: str, message: str):
        self.status, self.code, self.message = status, code, message


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def reject_constant(_value):
    raise ValueError("nonstandard JSON constant")


def check_json_depth(text: str) -> None:
    # Bound structural nesting independent of interpreter recursion limits.
    depth = 0
    quoted = escaped = False
    for char in text:
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char in "[{":
            depth += 1
            if depth > 8:
                raise ValueError("JSON nesting exceeds limit")
        elif char in "]}":
            depth -= 1


async def read_json(request: Request):
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise TransportError(400, "INVALID_CONTENT_TYPE", "Expected application/json.")
    lengths = request.headers.getlist("content-length")
    if lengths:
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit() or len(lengths[0]) > 20:
            raise TransportError(400, "INVALID_CONTENT_LENGTH", "Invalid content length.")
        if int(lengths[0]) > MAX_BODY_BYTES:
            raise TransportError(413, "REQUEST_TOO_LARGE", "Request body exceeds the size limit.")
    body = bytearray()
    try:
        async for chunk in request.stream():
            if len(chunk) > MAX_BODY_BYTES - len(body):
                raise TransportError(413, "REQUEST_TOO_LARGE", "Request body exceeds the size limit.")
            body.extend(chunk)
    except ClientDisconnect:
        raise TransportError(400, "INCOMPLETE_REQUEST", "Request body was incomplete.") from None
    if lengths and len(body) != int(lengths[0]):
        raise TransportError(400, "INVALID_CONTENT_LENGTH", "Invalid content length.")
    try:
        text = body.decode("utf-8")
        check_json_depth(text)
        return json.loads(text, object_pairs_hook=unique_pairs, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        raise TransportError(400, "INVALID_JSON", "Malformed or ambiguous JSON.") from None


def create_app(predictor: ForecastPredictor | None) -> FastAPI:
    """Predictor is injected only by trusted local application code, never HTTP."""
    service = FastAPI(title="PJM Demand Forecast — Synthetic Reference Service", version="0.1.0")

    @service.get("/health")
    def health():
        return {"status": "ok"}

    @service.get("/ready", responses={503: {"description": "Predictor unavailable"}})
    def ready():
        if predictor is None:
            return error(503, "PREDICTOR_UNAVAILABLE", "Predictor is unavailable.")
        return {"status": "ready", "model_id": MODEL_ID, "execution_mode": EXECUTION_MODE}

    @service.post(
        "/v1/forecast", response_model=ForecastResponse,
        responses={code: {"description": msg} for code, msg in (
            (400, "Invalid JSON"), (413, "Request too large"), (422, "Invalid forecast request"),
            (503, "Predictor unavailable"), (500, "Internal prediction failure"))},
        openapi_extra={"requestBody": {"required": True, "content": {"application/json": {"schema": REQUEST_SCHEMA}}}},
    )
    async def predict(request: Request):
        try:
            raw = await read_json(request)
            if predictor is None:
                return error(503, "PREDICTOR_UNAVAILABLE", "Predictor is unavailable.")
            result = await run_in_threadpool(forecast, raw, predictor)
            return ForecastResponse.model_validate(result)
        except TransportError as exc:
            return error(exc.status, exc.code, exc.message)
        except RequestError as exc:
            return error(422, exc.code, exc.message)
        except Exception:
            logger.error("Forecast request failed internally")
            return error(500, "PREDICTION_FAILURE", "Forecast could not be completed.")

    return service


app = create_app(SyntheticWeeklyNaive())
