"""Bounded, read-only diagnostics for the v1 synthetic serving request contract.

Diagnostic rules mirror the documented contract; the serving validator remains
authoritative. No dataset access, inference, or provenance attestation.
"""
from datetime import datetime, timedelta, timezone
import math
import re

MAX_ROWS = 100_000
MAX_REQUEST_ROWS = 256
UTC_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:00:00Z", re.ASCII)


def utc_hour(value):
    if type(value) is not str or not UTC_PATTERN.fullmatch(value):
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def origin_hour(value):
    dt = utc_hour(value)
    if dt is None or dt.hour != 0:
        return None
    try:
        dt - timedelta(hours=167)
        dt + timedelta(hours=24)
    except OverflowError:
        return None
    return dt


def finite_number(value):
    if type(value) not in (int, float):
        return None
    try:
        result = float(value)
    except OverflowError:
        return None
    return result if math.isfinite(result) else None


def positive_demand(value):
    n = finite_number(value)
    return n is not None and n > 0


def exact_fields(value, names):
    return type(value) is dict and len(value) == len(names) and set(value) == set(names)


def rows(value, maximum=MAX_ROWS):
    return type(value) in (list, tuple) and len(value) <= maximum


def report_base(kind):
    return {"schema_version": "v1", "report_type": kind,
            "input_provenance": "UNVERIFIED",
            "limitations": ["IN_MEMORY_DIAGNOSTICS_ONLY", "NO_PROVENANCE_ATTESTATION"]}


def inspect_input_quality(raw):
    r = report_base("MON-04")
    codes = set()
    r.update(status="INVALID", expected_observations=48, supplied_rows=None,
             present_required_identities=None, valid_required_identities=None,
             missing_required_identities=None, invalid_required_identities=None,
             duplicate_identities=None, duplicate_rows=None, unexpected_rows=None,
             after_cutoff_rows=None, invalid_timestamp_rows=None,
             invalid_measurement_rows=None, malformed_rows=None,
             timestamp_completeness=None, valid_feature_coverage=None,
             latest_valid_required_age_hours=None, latest_valid_required_cutoff_gap_hours=None,
             origin_eligible=False)
    if not exact_fields(raw, ("origin_utc", "observations")):
        codes.add("INVALID_REQUEST_FIELDS")
    else:
        origin = origin_hour(raw["origin_utc"])
        observations = raw["observations"]
        if origin is None:
            codes.add("INVALID_ORIGIN")
        if type(observations) is not list or len(observations) > MAX_REQUEST_ROWS:
            codes.add("INVALID_OBSERVATION_COLLECTION")
        if not codes:
            required = {origin + timedelta(hours=h-lag) for lag in (48, 168) for h in range(1,25)}
            cutoff = origin - timedelta(hours=24)
            seen = {}
            good = set()
            malformed = invalid_time = invalid_value = unexpected = after = 0
            for row in observations:
                shape_ok = exact_fields(row, ("period_utc", "demand_mwh"))
                malformed += not shape_ok
                if type(row) is not dict:
                    continue
                dt = utc_hour(row.get("period_utc"))
                valid = positive_demand(row.get("demand_mwh"))
                invalid_value += not valid
                if dt is None:
                    invalid_time += 1
                    continue
                seen[dt] = seen.get(dt, 0) + 1
                unexpected += dt not in required
                after += dt > cutoff
                if shape_ok and valid and dt in required:
                    good.add(dt)
            present = required.intersection(seen)
            valid_ids = {dt for dt in good if seen[dt] == 1}
            duplicate_ids = sum(n > 1 for n in seen.values())
            duplicate_rows = sum(n-1 for n in seen.values())
            missing = len(required - present)
            invalid_required = len(present - valid_ids)
            for count, code in ((malformed,"INVALID_OBSERVATION_FIELDS"), (invalid_time,"INVALID_OBSERVATION_TIMESTAMP"),
                                (invalid_value,"INVALID_DEMAND"), (duplicate_ids,"DUPLICATE_OBSERVATION"),
                                (missing,"MISSING_REQUIRED_OBSERVATION"), (unexpected,"UNEXPECTED_OBSERVATION"),
                                (after,"OBSERVATION_AFTER_CUTOFF")):
                if count:
                    codes.add(code)
            if len(observations) != 48:
                codes.add("INVALID_OBSERVATION_COUNT")
            latest = max(valid_ids) if valid_ids else None
            r.update(supplied_rows=len(observations), present_required_identities=len(present),
                     valid_required_identities=len(valid_ids), missing_required_identities=missing,
                     invalid_required_identities=invalid_required, duplicate_identities=duplicate_ids,
                     duplicate_rows=duplicate_rows, unexpected_rows=unexpected, after_cutoff_rows=after,
                     invalid_timestamp_rows=invalid_time, invalid_measurement_rows=invalid_value,
                     malformed_rows=malformed, timestamp_completeness=len(present)/48,
                     valid_feature_coverage=len(valid_ids)/48,
                     latest_valid_required_age_hours=(origin-latest).total_seconds()/3600 if latest else None,
                     latest_valid_required_cutoff_gap_hours=(cutoff-latest).total_seconds()/3600 if latest else None)
    r.update(status="VALID" if not codes else "INVALID", origin_eligible=not codes,
             diagnostic_codes=sorted(codes))
    return r
