"""WP-03.2B.4A synthetic-only tests. Not executed during source preparation."""

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json

import pytest

from grid_demand.forecasting_evaluation import ErrorMetrics, ValidationReport
from grid_demand.forecasting_tracking_contract import (
    CandidateRunSpec,
    DevelopmentProvenance,
    EXPECTED_GENUINE_FINGERPRINTS,
    TrackingContractError,
    prepare_tracking_payload,
)


ZERO = "0" * 64
ONE = "1" * 64
TWO = "2" * 64
THREE = "3" * 64


def provenance(kind="synthetic"):
    digests = (
        {"bundle_manifest_sha256": ONE, "train_integrity_sha256": TWO,
         "validation_integrity_sha256": THREE}
        if kind == "synthetic" else EXPECTED_GENUINE_FINGERPRINTS
    )
    return DevelopmentProvenance(
        evidence_kind=kind,
        source_archives=(("B1.zip", ONE), ("B2.zip", TWO), ("B3.zip", THREE)),
        source_code_sha256=ZERO,
        python_version="3.12.9",
        sklearn_version="1.9.1",
        mlflow_version="3.18.0",
        **digests,
    )


def sample_report():
    # Deliberately fabricated two eligible origins, with one non-scorable target.
    # Monthly slice dates are not implied by these synthetic summary counts.
    total = 47
    return ValidationReport(
        forecast_origins=2,
        prediction_rows=48,
        scorable_rows=total,
        nonscorable_rows=1,
        scoring_coverage=47 / 48,
        overall=ErrorMetrics(total, 10.0, 12.0, -2.0),
        by_horizon=tuple(
            (h, ErrorMetrics(1 if h == 1 else 2, 10.0, 12.0, -2.0))
            for h in range(1, 25)
        ),
        by_target_month=tuple(
            (m, ErrorMetrics(47, 10.0, 12.0, -2.0) if m == 1 else ErrorMetrics(0, None, None, None))
            for m in range(1, 13)
        ),
        scheduled_origins=3,
        issuance_coverage=2 / 3,
        scoring_key_sha256=ONE,
        scoring_evidence_sha256=TWO,
    )


def ridge():
    return CandidateRunSpec(
        "ridge_a1", "ridge", (("alpha", 1.0),),
        fit_rows=700,
        fit_cutoff_utc=datetime(2023, 12, 31, tzinfo=timezone.utc),
        excluded_nonscorable=5,
        excluded_late_labels=4,
    )


def test_synthetic_payload_is_deterministic_and_summary_only():
    payload1 = prepare_tracking_payload(ridge(), provenance(), sample_report())
    payload2 = prepare_tracking_payload(ridge(), provenance(), sample_report())
    assert payload1 == payload2
    assert payload1.config_sha256 == hashlib.sha256(dict(payload1.artifacts)["run-configuration.json"]).hexdigest()
    assert dict(payload1.metrics)["validation_predictions"] == 48.0
    assert dict(payload1.tags)["protocol_freeze"] == "not_frozen"
    for basename, content in payload1.artifacts:
        assert basename in {"run-configuration.json", "validation-diagnostics.json"}
        assert content.endswith(b"\n")
        decoded = json.loads(content)
        assert isinstance(decoded, dict)
        for forbidden in (b"lag_48_mwh\":123", b"target_mwh\":", b"lineage\":", b"C:\\\\Users", b"password"):
            assert forbidden not in content


def test_weekly_naive_records_no_false_fit_claim():
    descriptor = CandidateRunSpec("weekly_naive", "naive_168", (("lag_hours", 168),), None, None)
    payload = prepare_tracking_payload(descriptor, provenance(), sample_report())
    assert dict(payload.params)["fit_rows"] == "none"
    assert dict(payload.tags)["candidate_id"] == "weekly_naive"


def test_genuine_provenance_requires_original_accepted_bundle_hashes():
    valid = provenance("genuine_development")
    assert valid.evidence_kind == "genuine_development"
    with pytest.raises(TrackingContractError, match="accepted development fingerprint"):
        replace(valid, train_integrity_sha256=ONE)


def test_heldout_descriptor_and_arbitrary_params_rejected():
    with pytest.raises(TrackingContractError, match="held-out"):
        replace(ridge(), identifier="held_out_best")
    with pytest.raises(TrackingContractError, match="exact allowlist"):
        replace(ridge(), parameters=(("alpha", 1), ("password", 42)))


def test_model_cutoff_must_be_the_preapproved_one():
    with pytest.raises(TrackingContractError, match="cutoff"):
        replace(ridge(), fit_cutoff_utc=datetime(2024, 1, 1, tzinfo=timezone.utc))


def test_nonfinite_hyperparameter_fails():
    with pytest.raises(TrackingContractError, match="finite numerical"):
        replace(ridge(), parameters=(("alpha", float("nan")),))


def test_bad_prediction_coverage_and_key_hash_fails():
    with pytest.raises(TrackingContractError, match="24-horizon"):
        prepare_tracking_payload(ridge(), provenance(), replace(sample_report(), prediction_rows=47))
    with pytest.raises(TrackingContractError, match="SHA-256"):
        prepare_tracking_payload(ridge(), provenance(), replace(sample_report(), scoring_key_sha256="bad"))


def test_missing_diagnostic_slice_fails():
    report = sample_report()
    with pytest.raises(TrackingContractError, match="24 ordered"):
        prepare_tracking_payload(ridge(), provenance(), replace(report, by_horizon=report.by_horizon[:-1]))


def test_empty_scorable_set_cannot_be_logged_as_accuracy():
    report = sample_report()
    all_empty = replace(
        report, scorable_rows=0, nonscorable_rows=48, scoring_coverage=0.0,
        overall=ErrorMetrics(0, None, None, None),
        by_horizon=tuple((h, ErrorMetrics(0, None, None, None)) for h in range(1, 25)),
        by_target_month=tuple((m, ErrorMetrics(0, None, None, None)) for m in range(1, 13)),
    )
    with pytest.raises(TrackingContractError, match="unscorable"):
        prepare_tracking_payload(ridge(), provenance(), all_empty)


def test_naive_with_fit_claim_rejected():
    with pytest.raises(TrackingContractError, match="must not report model fitting"):
        CandidateRunSpec("naive_wrong", "naive_48", (("lag_hours", 48),), 10,
                         datetime(2023, 12, 31, tzinfo=timezone.utc))
