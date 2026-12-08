# Electric Grid Demand Forecasting and MLOps Reference System

An independent educational ML engineering portfolio project built around hourly electricity demand for the PJM balancing authority, using U.S. Energy Information Administration (EIA) Form EIA-930 data. It demonstrates data-quality controls, chronological ML development, reproducible local workflows, synthetic serving, monitoring and engineering verification. It is not a production deployment.

## Historical forecasting results

The frozen histogram gradient boosting estimator (`hgb_100_005_15`) was evaluated retrospectively on 2025 observations, using a common scoring mask. The development periods were 2022–2023 (training) and 2024 (validation), with December 2021 warmup. Forecasts were issued in a simulated daily UTC-midnight schedule for horizons 1–24; 8,760 forecast identities were issued and 8,759 were scorable for all three methods. The last target falls outside the acquisition boundary.

| Method | MAE (MWh) | RMSE (MWh) | Mean signed error (MWh) |
|---|---:|---:|---:|
| Histogram gradient boosting | 5,804.75 | 7,957.01 | -2,038.00 |
| Two-day persistence | 7,324.86 | 9,593.95 | -136.34 |
| Weekly naive | 8,397.10 | 11,565.86 | -172.48 |

MAE reductions were 20.75% and 30.87% against the two baselines, respectively. The fitted model also had greater systematic underprediction (prediction minus actual). Historical results were reproduced exactly in the separately controlled V9 operational revalidation in December 2026. This is not a fresh unseen test or evidence of historical real-time forecasts. The conservative information cutoff does not establish original data availability or source transaction consistency.

## Repository architecture

```mermaid
flowchart LR
  E[EIA source and validation] --> Q[Snapshot and quality controls]
  Q --> F[Chronological features and targets]
  F --> T[Development models and evaluation]
  T --> L[Local MLflow summaries]
  S[Synthetic fixture] --> P[Weekly-naive predictor]
  P --> A[FastAPI serving]
  P --> O[Offline pipeline]
  O --> V[Independent semantic verification]
  M[Opt-in monitoring] -.-> A
  M -.-> O
```

The historical genuine evaluation and the public synthetic serving path are distinct. The API does not serve the historical HGB estimator. The exact V9 operational implementation and private evidence are not distributed here; see [operational assurance](docs/operational-assurance.md).

| Component | Location |
|---|---|
| Acquisition, eligibility, snapshot storage, historical disposition | `grid_demand/` |
| Feature engineering, development models, evaluation, local MLflow contracts | `grid_demand/forecasting_*.py` |
| Synthetic FastAPI service | `forecast_api/` |
| Sequential synthetic pipeline and monitoring | `grid_demand/pipeline*.py` and monitoring modules |
| Isolated build contexts, local CI, pipeline CLI | `scripts/` |
| Regression tests and supporting CSV batch example | `tests/`, `batch_processing/` |

## Local exploration

See the [operating guide](docs/local-operating-guide.md) for a bounded synthetic demonstration and test scope. The declared dependency manifests describe the historical direct pins, not a transitive lock or verified fresh install. Review them before installing in a new isolated environment. No EIA credential or genuine model is necessary for the synthetic serving/pipeline demonstrations. The GitHub Actions workflow is manual-dispatch only; hosted execution of this edition is not established.

## Evidence and limitations

**Selected public-edition regression (December 8, 2026): 542 passed, 6 skipped, 0 failures and 0 errors across 22 of 33 test modules (548 cases, 15.05 s reported by pytest).** The Windows regression ran against Candidate 001; this edition differs only in three documentation files. All executable source, tests and configuration remain byte-identical. The six skips concern unavailable symbolic-link creation on the host. The other eleven modules were outside this regression scope. No new regression was run after the documentation update. Historical local combined regression: 338 passed, 2 skipped, 0 failed. Historical V9 focused verification: 62 accepted cases (57 unit/synthetic, 5 integration). These are separate, overlapping evidence scopes, not additive counts. The project does not establish cloud deployment, production SLOs, persistent telemetry, portable reproduction of the private genuine run, or resilience to hostile concurrent writers/power loss.

- [Architecture](docs/system-architecture.md)
- [Reproducibility and methodology](docs/reproducibility.md)
- [Requirements traceability](docs/requirements-traceability.md)
- [Operational assurance](docs/operational-assurance.md)
- [Development provenance and AI assistance](docs/provenance.md)
- [Data attribution and third-party materials](docs/third-party-materials.md)

Developed through an interactive learning process with substantial OpenAI ChatGPT assistance, including engineering design, code generation, debugging, testing and review. The project owner executed the reported local experiments and approved their scope. No repository-wide open-source license has been granted.
