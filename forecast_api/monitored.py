"""Opt-in ASGI observation. Existing FastAPI entry point remains unchanged."""
import asyncio
import time
from grid_demand.operational_monitoring import best_effort, classify_http, new_id, note_gap

ROUTES = {("GET", "/health"): "health", ("GET", "/ready"): "ready", ("POST", "/v1/forecast"): "forecast"}


class MonitoredASGI:
    def __init__(self, app, collector, *, _reference=False):
        self.app, self.collector = app, collector
        self._mode = "SYNTHETIC_REFERENCE" if _reference else "UNVERIFIED"

    async def __call__(self, scope, receive, send):
        operation = ROUTES.get((scope.get("method"), scope.get("path"))) if scope.get("type") == "http" else None
        if operation is None:
            return await self.app(scope, receive, send)
        try:
            execution_id, tick = new_id(), time.monotonic_ns()
        except Exception:
            note_gap(self.collector, error=True)
            return await self.app(scope, receive, send)
        status = None
        complete = False
        body_complete = False
        trailers_expected = False
        send_failed = False
        outcome, error = "INCOMPLETE", "INCOMPLETE_EXECUTION"

        async def observe_send(message):
            nonlocal status, complete, body_complete, trailers_expected, send_failed
            # Observe only metadata, after the downstream send succeeds.
            try:
                await send(message)
            except BaseException:
                send_failed = True
                raise
            if message.get("type") == "http.response.start":
                value = message.get("status")
                if type(value) is int and 100 <= value <= 599:
                    status = value
                trailers_expected = message.get("trailers", False)
            elif message.get("type") == "http.response.body" and not message.get("more_body", False):
                body_complete = True
                complete = not trailers_expected
            elif message.get("type") == "http.response.trailers" and not message.get("more_trailers", False):
                complete = body_complete and trailers_expected

        try:
            result = await self.app(scope, receive, observe_send)
            if complete and not send_failed and status is not None:
                outcome, error = classify_http(status)
            return result
        except asyncio.CancelledError:
            raise
        except Exception:
            if not send_failed:
                outcome, error = "EXECUTION_FAILURE", "APPLICATION_EXCEPTION"
            raise
        finally:
            try:
                duration = time.monotonic_ns() - tick
                best_effort(self.collector, execution_id=execution_id, component="forecast_api",
                            operation=operation, outcome=outcome, error_category=error,
                            http_status=status, duration_ns=duration, execution_mode=self._mode)
            except Exception:
                note_gap(self.collector, error=True)


def create_monitored_app(collector):
    """Wrap the existing trusted local synthetic reference app, not a user predictor."""
    from forecast_api.main import app
    return MonitoredASGI(app, collector, _reference=True)
