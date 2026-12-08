"""Bounded, process-local operational telemetry. No payloads or file I/O."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from threading import Lock
from uuid import uuid4
import re

OPERATIONS = frozenset({"health", "ready", "forecast", "pipeline", "stage"})
STAGES = ("P01", "P02", "P03", "P04", "P05")
OUTCOMES = frozenset({"SUCCESS", "CLIENT_REJECTED", "UNAVAILABLE", "INTERNAL_FAILURE",
                      "EXECUTION_FAILURE", "INCOMPLETE", "OTHER_HTTP", "EVIDENCE_UNAVAILABLE"})
ERRORS = frozenset({"HTTP_CLIENT", "HTTP_UNAVAILABLE", "HTTP_INTERNAL", "HTTP_OTHER",
                    "APPLICATION_EXCEPTION", "INCOMPLETE_EXECUTION", "PIPELINE_STAGE_FAILED",
                    "EVIDENCE_UNAVAILABLE", "PIPELINE_EXCEPTION"})


def new_id():
    return uuid4().hex


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def valid_time(value):
    if type(value) is not str or len(value) != 27 or not value.endswith("Z"):
        return False
    try:
        return datetime.fromisoformat(value).isoformat(timespec="microseconds").replace("+00:00", "Z") == value
    except ValueError:
        return False


def classify_http(status):
    if status == 200:
        return "SUCCESS", None
    if 400 <= status <= 499:
        return "CLIENT_REJECTED", "HTTP_CLIENT"
    if status == 503:
        return "UNAVAILABLE", "HTTP_UNAVAILABLE"
    if 500 <= status <= 599:
        return "INTERNAL_FAILURE", "HTTP_INTERNAL"
    return "OTHER_HTTP", "HTTP_OTHER"


@dataclass(frozen=True, slots=True)
class Event:
    schema_version: str
    event_id: str
    execution_id: str
    timestamp_utc: str
    component: str
    operation: str
    stage: str | None
    outcome: str
    duration_ns: int | None
    http_status: int | None
    error_category: str | None
    execution_mode: str
    input_provenance: str

    def __post_init__(self):
        def require(ok):
            if not ok:
                raise ValueError("INVALID_MONITORING_EVENT")
        require(type(self.schema_version) is str and self.schema_version == "v1")
        require(type(self.component) is str and type(self.execution_mode) is str and type(self.input_provenance) is str)
        require(self.stage is None or type(self.stage) is str)
        require(type(self.event_id) is str and re.fullmatch(r"[0-9a-f]{32}", self.event_id))
        require(type(self.execution_id) is str and re.fullmatch(r"(?:run-)?[0-9a-f]{32}", self.execution_id))
        require(valid_time(self.timestamp_utc))
        require(type(self.operation) is str and self.operation in OPERATIONS)
        require(type(self.outcome) is str and self.outcome in OUTCOMES)
        require(self.error_category is None or (type(self.error_category) is str and self.error_category in ERRORS))
        require(self.duration_ns is None or (type(self.duration_ns) is int and 0 <= self.duration_ns <= 2**63-1))
        require(self.http_status is None or (type(self.http_status) is int and 100 <= self.http_status <= 599))
        require(self.execution_mode in ("SYNTHETIC_REFERENCE", "UNVERIFIED"))
        require(self.input_provenance in ("SYNTHETIC_FIXTURE", "UNVERIFIED"))
        if self.component == "forecast_api":
            require(self.operation in ("health", "ready", "forecast") and self.stage is None)
            require(self.input_provenance == "UNVERIFIED" and not self.execution_id.startswith("run-"))
            if self.outcome in ("EXECUTION_FAILURE", "INCOMPLETE"):
                require(self.error_category == ("APPLICATION_EXCEPTION" if self.outcome == "EXECUTION_FAILURE" else "INCOMPLETE_EXECUTION"))
            else:
                require(self.http_status is not None and (self.outcome, self.error_category) == classify_http(self.http_status))
        elif self.component == "pipeline":
            require(self.operation in ("pipeline", "stage") and self.http_status is None)
            require(self.execution_mode == "SYNTHETIC_REFERENCE")
            require(self.outcome != "SUCCESS" or self.operation == "stage" or self.input_provenance == "SYNTHETIC_FIXTURE")
            require(self.stage in STAGES if self.operation == "stage" else
                    (self.stage is None or (self.outcome == "EXECUTION_FAILURE" and self.stage in STAGES)))
            require(self.operation != "stage" or self.execution_id.startswith("run-"))
            require((self.outcome, self.error_category) in (("SUCCESS", None), ("EXECUTION_FAILURE", "PIPELINE_STAGE_FAILED"), ("EXECUTION_FAILURE", "PIPELINE_EXCEPTION"), ("EVIDENCE_UNAVAILABLE", "EVIDENCE_UNAVAILABLE")))
            require(self.operation != "stage" or self.outcome == "SUCCESS" or self.error_category == "PIPELINE_STAGE_FAILED")
            require(self.error_category != "PIPELINE_STAGE_FAILED" or self.stage in STAGES)
            require(self.error_category != "PIPELINE_EXCEPTION" or self.stage is None)
            require(self.outcome != "SUCCESS" or (self.execution_id.startswith("run-") and self.duration_ns is not None))
        else:
            require(False)


def make_event(*, execution_id, component, operation, outcome, duration_ns=None,
               stage=None, http_status=None, error_category=None,
               execution_mode="UNVERIFIED", input_provenance="UNVERIFIED", timestamp_utc=None):
    return Event("v1", new_id(), execution_id, utc_now() if timestamp_utc is None else timestamp_utc,
                 component, operation, stage, outcome, duration_ns, http_status,
                 error_category, execution_mode, input_provenance)


class Collector:
    """Keep first N events; count losses separately. No persistent/global registry."""
    def __init__(self, capacity=4096):
        if type(capacity) is not int or not 1 <= capacity <= 100_000:
            raise ValueError("INVALID_MONITORING_CAPACITY")
        self._capacity = capacity
        self._events = []
        self._ids = set()
        self._dropped = 0
        self._collection_errors = 0
        self._evidence_gaps = 0
        self._lock = Lock()

    def record(self, event):
        if type(event) is not Event:
            raise ValueError("INVALID_MONITORING_EVENT")
        with self._lock:
            if event.event_id in self._ids:
                self._collection_errors += 1
                return False
            if len(self._events) >= self._capacity:
                self._dropped += 1
                return False
            self._events.append(event)
            self._ids.add(event.event_id)
            return True

    def note_error(self):
        with self._lock:
            self._collection_errors += 1

    def note_evidence_gap(self):
        with self._lock:
            self._evidence_gaps += 1

    def report(self):
        with self._lock:
            events = tuple(self._events)
            dropped, errors, gaps = self._dropped, self._collection_errors, self._evidence_gaps
        groups = {}
        for operation in sorted(OPERATIONS):
            rows = [event for event in events if event.operation == operation]
            durations = [event.duration_ns for event in rows if event.duration_ns is not None]
            counts = {outcome: sum(event.outcome == outcome for event in rows) for outcome in sorted(OUTCOMES)}
            total = len(rows)
            groups[operation] = {"count": total, "outcomes": counts,
                                 "success_proportion": counts["SUCCESS"] / total if total else None,
                                 "non_success_proportion": (total-counts["SUCCESS"]) / total if total else None,
                                 "internal_failure_proportion": counts["INTERNAL_FAILURE"] / total if total else None,
                                 "duration_ns": {"count": len(durations), "mean": sum(durations)/len(durations) if durations else None,
                                                 "max": max(durations) if durations else None}}
        return {"schema_version": "v1", "scope": "process_local_collected_events", "capacity": self._capacity,
                "complete": not (dropped or errors or gaps), "retained_event_count": len(events),
                "dropped_event_count": dropped, "collection_error_count": errors,
                "evidence_gap_count": gaps, "operations": groups, "events": [asdict(e) for e in events]}


def best_effort(collector, **fields):
    """Ordinary telemetry exceptions never replace the underlying operation result."""
    try:
        collector.record(make_event(**fields))
    except Exception:
        note_gap(collector, error=True)


def note_gap(collector, *, error=False):
    try:
        if error:
            collector.note_error()
        else:
            collector.note_evidence_gap()
    except Exception:
        # A wholly failed sink cannot report its own failure. Acceptance requires
        # independent expected-versus-observed event reconciliation.
        pass
