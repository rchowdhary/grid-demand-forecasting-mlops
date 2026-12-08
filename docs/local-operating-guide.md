# Local operating guide

The commands below describe intended local use of the selected educational source. They are not evidence of a fresh execution of this edition. Use a fresh, trusted isolated environment; review the declared dependencies and their availability first. Do not use the original private evidence locations, genuine model, protected data or credentials. No command below is needed to establish the historical results.

## Environment and bounded CI tests

Python 3.12 is the intended interpreter family (historical native version 3.12.9). The CI manifest includes the serving dependencies, HTTPX and pytest. The development manifest includes additional ML and MLflow dependencies. Direct pins are not a transitive lock. With the intended dependencies already installed, the local CI test phase copies an allowlisted subset into a fresh temporary directory, filters inherited environment variables and runs the selected regression tests.

From the repository root in PowerShell:

```powershell
python -B scripts/run_ci_checks.py --repo (Get-Location).Path --phase tests
```

This is a limited CI subset, not the complete historical 338-test regression. Other tests include synthetic model fitting, mocked data acquisition and local temporary-file operations; inspect their scope before running them. Do not run against genuine protected inputs. The container phase is separate and not part of this command. The hosted workflow is manually dispatched only, and hosted execution of this edition is not verified.

## Synthetic offline pipeline

Use an existing dedicated external directory named `WP-04.5-synthetic-pipeline-runs-v1`, outside the source root and any Git ancestry. It must not be an historical evidence directory. For example, choose a fresh temporary workspace and create the required subdirectory there.

```powershell
$workspace = Join-Path ([System.IO.Path]::GetTempPath()) ('forecast-demo-' + [guid]::NewGuid().ToString('N'))
$outputRoot = Join-Path $workspace 'WP-04.5-synthetic-pipeline-runs-v1'
New-Item -ItemType Directory -Path $outputRoot -ErrorAction Stop | Out-Null
python -m scripts.run_forecast_pipeline run --output-root $outputRoot
```

The CLI returns `SUCCEEDED <run-name>` on success. Stop on nonzero exit and preserve the evidence. Replace the placeholder below with the actual newly returned run name:

```powershell
$runDirectory = Join-Path $outputRoot 'REPLACE_WITH_ACTUAL_NEW_RUN_NAME'
python -m scripts.run_forecast_pipeline verify --run-directory $runDirectory
```

A successful verification prints `VERIFIED <run-name>`. The pipeline uses a fixed fictional leap-day fixture, 24 ordered weekly-naive forecasts, independent semantic validation and a final success manifest. It never uses the frozen genuine estimator.

## Synthetic service and containers

`forecast_api/main.py` exposes the reference FastAPI app with `GET /health`, `GET /ready` and `POST /v1/forecast`. The request contract specifies a UTC-midnight origin and 48 historical observations for lag-48 and lag-168 features. The fixed synthetic example can be constructed by `grid_demand.pipeline_fixture.make_request()`. No model loading or genuine inference is implied. The forecast Docker context is constructed from an explicit allowlist using `scripts/prepare_forecast_context.py` (CI mode allows current bytes; release mode requires the historical exact pins). The local CI container phase builds two images and exercises synthetic serving; review Docker availability, context, resource usage, network access, port availability and cleanup behavior before separately undertaking it. Historical container controls and limitations are described in [architecture](system-architecture.md).

## Monitoring and batch support

Opt-in `create_monitored_app(collector)` and `run_monitored_pipeline(config, collector)` use a bounded local `Collector`. Separately invoked data, output, distribution and performance diagnostics do not create a persistent telemetry system. The supporting CSV example uses `python -m batch_processing path/to/input.csv`; it requires exactly one `status` header and recognizes `success` and `failed`. Optional `--output` uses exclusive creation. Use fictional inputs and fresh output paths only.

No exact V9 genuine execution instructions, artifacts or authority material are included. Historical outcomes are described separately in [operational assurance](operational-assurance.md).
