# Reproducibility and execution lineage

## Historical data and forecast design

The source is EIA Form EIA-930, respondent PJM, measurement D, hourly demand (MWh). The acquisition range is December 1, 2021 through January 1, 2026 (exclusive), in UTC. Historical acquisition used 216 windows, 35,808 expected hourly labels, 35,738 numeric observations, 69 explicit NULL observations and one missing timestamp. A reviewed source-coverage deficiency quarantined 143 numeric observations in TRAIN-097; these were prohibited as forecasting inputs or targets. Numeric source coverage does not imply forecast eligibility.

| Partition | Time span |
|---|---|
| Warmup | December 2021 |
| Training | 2022–2023 |
| Validation | 2024 |
| Held-out replay | 2025 |

Daily 00:00 UTC origins forecast the next 24 hour-ending labels. The latest permitted observation is T−24h; lag-48 and lag-168 observations are required. The seven model-vector columns are `lag_48_mwh`, `lag_168_mwh`, `horizon`, `target_weekday_sin`, `target_weekday_cos`, `target_month_sin`, `target_month_cos`. The fixed fitting cutoff is December 31, 2023 00:00 UTC. The historical frozen selected development configuration used 16,992 training rows; `HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, max_leaf_nodes=15, random_state=0, early_stopping=False)`. This retrospective chronological design does not prove original point-in-time EIA publication availability or transactional consistency across retrieved windows.

## Accepted historical aggregate results

365 daily origins, 8,760 forecast identities, 8,759 common scorable identities. The final target at January 1, 2026 00:00 UTC is outside the source boundary. Error is prediction minus actual. All error measures are in MWh.

| Method | MAE | RMSE | Mean signed error |
|---|---:|---:|---:|
| HGB | 5804.7456235904565 | 7957.0116699500295 | -2038.0018061189921 |
| Two-day persistence | 7324.8568329718 | 9593.94623572079 | -136.3371389428017 |
| Weekly naive | 8397.10115309967 | 11565.864614372753 | -172.48099098070557 |

Relative MAE reductions were 20.752777071884587% and 30.87202931397679%. The December 2026 V9 revalidation reproduced the historical aggregates exactly; it was not a new unseen evaluation. The public source does not include the private frozen estimator, original inputs, prediction rows, or operational authority and audit materials. Exact reproduction of the genuine run is not established from this edition alone.

## Environment and deterministic synthetic computation

Historical native Python 3.12.9; historical Docker 27.4.0, Linux amd64 image. The four requirements files record declared direct pins and includes. No clean-install or transitive lock guarantee. The Dockerfiles preserve historical base-image digest references. `scripts/prepare_forecast_context.py` distinguishes current-source CI copying and historical exact release fingerprint checking. These bindings are not a general-purpose supply-chain attestation.

Two historical synthetic pipeline runs had byte-identical request, forecast and verification artifacts with distinct run identities/manifests. Historical independent verification covered 48 horizons, 96 observations, 10 stage records, eight transcripts and four negative paths. SHA-256 and semantic validation establish consistency, not authentication against an attacker who can replace all inputs. No power-loss guarantee.

## Verification status separation

| Historical checkpoint | Passed | Skipped | Failed |
|---|---:|---:|---:|
| WP-04.5D.3 | 203 | 2 | 0 |
| WP-05.2B.1 | 49 | 0 | 0 |
| WP-05.3C.1 | 86 | 0 | 0 |
| Later integrated WP-05 regression | 338 | 2 | 0 |

The first three were separate executions, not a single combined run. The later combined regression was accepted separately. V9 verification had 57 unit/synthetic and five integration cases, plus separate native observations and interactive compatibility scenarios. These are historical evidence, not execution of this selected source edition. Two historical skips concern host capability to create symlinks. Hosted CI and full cross-platform coverage remain unestablished. See [operational assurance](operational-assurance.md) for the genuine operational closeout.

## Selected public-edition regression

On December 8, 2026, Candidate 001 was verified in an isolated workspace using the existing Windows environment. Its 100 file fingerprints matched before and after execution. The subsequent Candidate 002 changes only README, reproducibility and requirements traceability documentation; all 97 other files are byte-identical. Runtime evidence therefore refers to Candidate 001, not a new execution of Candidate 002.

| Cases | Passed | Skipped | Failed | Errors |
|---:|---:|---:|---:|---:|
| 548 | 542 | 6 | 0 | 0 |

Pytest reported 15.05 s; launcher-measured subprocess duration was 16.422 s, with exit code 0 and no timeout. Six direct CI dependency versions were reconciled by metadata (FastAPI, HTTPX, Pydantic, pytest, Starlette and Uvicorn); this was not a package-content attestation.

Selected test modules (22 of 33 retained modules):

- `tests/test_batch_summary.py`
- `tests/test_cli.py`
- `tests/test_cli_invalid_records.py`
- `tests/test_cli_output.py`
- `tests/test_csv_io.py`
- `tests/test_csv_schema.py`
- `tests/test_validation.py`
- `tests/test_workflow.py`
- `tests/test_grid_demand_forecast_contract.py`
- `tests/test_grid_demand_forecasting_core_draft.py`
- `tests/test_grid_demand_serving.py`
- `tests/test_forecast_api.py`
- `tests/test_ci_tooling.py`
- `tests/test_forecast_pipeline.py`
- `tests/test_data_model_monitoring.py`
- `tests/test_operational_monitoring.py`
- `tests/test_grid_demand_eia_source.py`
- `tests/test_grid_demand_eligibility.py`
- `tests/test_grid_demand_historical_plan.py`
- `tests/test_grid_demand_validation.py`
- `tests/test_grid_demand_provenance.py`
- `tests/test_grid_demand_snapshot_store.py`

The six skips were `test_ci_tooling.py::test_symlink_rejected`, `test_forecast_pipeline.py::test_symlink_root`, and `test_grid_demand_snapshot_store.py::test_symlink_refused` for root, staging, snapshots and artifact cases. All reported unavailable symbolic-link creation; those behaviors were not demonstrated on this host. The remaining eleven modules were not exercised in this selected regression. No genuine data access, model fitting, frozen-model loading, genuine prediction or new evaluation was part of its authorized scope. No new Docker runtime, hosted CI, clean installation, OS sandbox isolation or comprehensive platform compatibility was established. The selected regression is not equivalent to running every retained test. Raw native evidence remains private.
