# System architecture

Scope: selected forecasting reference source and historical local engineering, not a deployed production system.

## Boundaries

The earlier batch CLI is supporting material; the Wine exercise is excluded. WP-02 EIA/PJM demand acquisition and the validated data foundation are distinct from WP-03 genuine evaluation. Historical 2025 evaluation results were accepted with qualifications, and a separate V9 operational revalidation subsequently succeeded. Neither the frozen estimator nor the private V9 execution system is distributed here. All three earlier terminated genuine attempts remain failures. WP-04/05 serving and pipeline execution remain synthetic-only.

```mermaid
flowchart TD
  A[WP-02 historical data foundation] --> B[WP-03 historical evaluation]
  S[Deterministic synthetic observations] --> F[Shared synthetic predictor facade]
  C[Schedule and feature contracts] --> F
  F --> H[FastAPI reference app]
  F --> P[Offline sequential pipeline]
  H --> D[Restricted local Docker runtime]
  P --> V[Independent verification and run evidence]
  M[Opt-in operational telemetry] -. observes .-> H
  M -. observes .-> P
  Q[Separately invoked data/output/distribution/performance diagnostics]
  I[Allowlisted local CI] -. checks .-> H
  I -. checks .-> P
```

The diagram is logical, not proof of an integrated deployed data-to-trained-model pipeline. WP-05 diagnostics are separately invoked mechanisms, not automatically wired into the original endpoints or pipeline.

## Forecast contracts

Daily canonical UTC midnight issuance, latest permitted observation T minus 24 hours, exactly 48 required observations at lags 48 and 168; validate schedule, source cutoff, unique canonical timestamps and finite positive demand. The 24 x 7 feature matrix feeds the shared facade; `synthetic_weekly_naive_v1` selects the weekly-lag feature, not a fitted estimator. Response schema v1 identifies PJM, D, MWh, origin, source cutoff, model identity, synthetic execution mode and 24 ordered hourly predictions with target timestamps. API routes: `GET /health`, `GET /ready`, `POST /v1/forecast`.

## Local packaging and CI

`Dockerfile.forecast`, `Dockerfile.forecast.dockerignore`, `requirements-serving.txt`, context preparation scripts and CI controller support isolated build/verification. Accepted image `production-ml-forecast:wp04-synthetic-v1`, Linux amd64, runtime user 10001:10001, read-only root, dropped capabilities, no-new-privileges, no host mounts, bounded resources and loopback-bound host port. Docker 27.4.0 has a documented pre-v28 localhost networking caveat; loopback binding alone is not a universal isolation guarantee. Original image and stopped runtime container are historical evidence, not active services.

The selected CI workflow is manual-dispatch only and uses read-only contents permission, commit-pinned actions, no persistent checkout credentials, 25-minute job timeout and separate batch and forecast Docker contexts. Historical native actionlint 1.7.12 passed with ShellCheck/Pyflakes disabled and no attestation verification. Local CI-equivalent verification is not hosted GitHub Actions execution. Development CI permits source evolution; immutable release verification retains exact pins.

## Offline pipeline

`grid_demand/pipeline.py`, `pipeline_contract.py`, `pipeline_evidence.py`, `pipeline_fixture.py`, `pipeline_verification.py` and `scripts/run_forecast_pipeline.py` support five sequential stages: P01 preflight and unique run identity; P02 deterministic request; P03 forecast; P04 independent verification; P05 integrity and success manifest written last. No automatic retries/resume, distributed scheduler, actual data ingestion or trained-model execution. Controlled failure diagnostics are attempted, not guaranteed under disk failure. Fixed synthetic fixture and evidence behavior are described in [reproducibility](reproducibility.md).

## Monitoring interfaces

| Requirement | Implementation and boundary |
|---|---|
| MON-01 | `grid_demand/operational_monitoring.py`: `Collector(capacity=4096)` retains first N events, counts losses, `report()`; duration measurements are bounded local observations. |
| MON-02 | `make_event(...)` supports execution identity, component, operation, outcome, stage, duration, HTTP status, error category, execution mode, input provenance and timestamp. No payload capture or file I/O in operational telemetry. |
| MON-03 | `classify_http(status)`, `best_effort(collector, **fields)` and gap/error tracking. Ordinary telemetry exceptions do not replace the underlying result. |
| MON-04 | `grid_demand/data_quality_monitoring.py`: `inspect_input_quality(raw)`; serving validator remains authoritative, no dataset access or provenance attestation. |
| MON-05 | `grid_demand/forecast_output_monitoring.py`: `inspect_forecast_output(request, forecast)` inspects synthetic v1 response. |
| MON-06 | `grid_demand/distribution_monitoring.py`: `summarize_distribution(values, metadata)`, `compare_distributions(reference, comparison)`; descriptive only, no drift alerts. |
| MON-07 | `grid_demand/performance_monitoring.py`: `calculate_forecast_performance(predictions, targets, eligibility, *, model_id)`; explicit expected population, single predictor/partition, supplied eligibility, no fitting or I/O. Not WP-03 evaluation worker. |

`forecast_api/monitored.py` exposes `create_monitored_app(collector)` for the trusted reference app; existing FastAPI entry point unchanged. `grid_demand/pipeline_monitoring.py` exposes `run_monitored_pipeline(config, collector)` for the unchanged synthetic-only pipeline; does not modify run artifacts. Terminal duration covers original call, not subsequent verification; P05 retains pre-manifest-write timing semantics. No persistent/global telemetry registry, deployed alerts, service-level objectives or incident response are established.

## Evidence and limitations

[Requirements traceability](requirements-traceability.md), [reproducibility](reproducibility.md) and [operational assurance](operational-assurance.md) distinguish historical acceptance from this edition. Historical genuine results are reported, but exact genuine evaluation reproduction from this source alone is not established. No hosted CI execution of this edition, cloud deployment or production readiness is established.
