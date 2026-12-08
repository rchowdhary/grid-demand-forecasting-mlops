# Third-party materials and attribution

## Data source

U.S. Energy Information Administration (EIA), Form EIA-930 / Hourly Electric Grid Monitor, hourly actual demand for PJM (`respondent=PJM`, `type=D`, `frequency=hourly`, MWh). API v2 route: `electricity/rto/region-data/data`.

- [EIA Hourly Electric Grid Monitor](https://www.eia.gov/electricity/gridmonitor/)
- [EIA Open Data](https://www.eia.gov/opendata/)
- [EIA Copyrights and Reuse](https://www.eia.gov/about/copyrights_reuse.php)
- [EIA API Terms of Service](https://www.eia.gov/opendata/terms-of-service.php)

EIA is credited as source, not as an endorser. Raw retrieved observations, protected evaluation records and credentials are not distributed. The documented results are the project's historical aggregate analysis. EIA reuse conditions and any applicable third-party restrictions remain relevant to independently obtained data.

## Python dependencies

The following are directly declared dependency projects; the requirements manifests specify the historical pins. Links point to upstream package metadata and license information. License notices applicable to downloaded distributions remain with those distributions. This table is a direct-dependency summary, not a full transitive or binary redistribution audit.

| Package | License family reported for the project | Upstream metadata |
|---|---|---|
| FastAPI | MIT | https://pypi.org/project/fastapi/ |
| Uvicorn | BSD-3-Clause | https://pypi.org/project/uvicorn/ |
| NumPy | BSD-3-Clause; additional bundled-component notices | https://pypi.org/project/numpy/ |
| scikit-learn | BSD-3-Clause | https://pypi.org/project/scikit-learn/ |
| joblib | BSD-3-Clause | https://pypi.org/project/joblib/ |
| HTTPX | BSD-3-Clause | https://pypi.org/project/httpx/ |
| pytest | MIT | https://pypi.org/project/pytest/ |
| HTTPX2 | BSD-3-Clause | https://pypi.org/project/httpx2/ |
| MLflow | Apache-2.0 | https://pypi.org/project/mlflow/ |
| Pydantic | MIT | https://pypi.org/project/pydantic/ |
| Starlette | BSD-3-Clause | https://pypi.org/project/starlette/ |

The Dockerfiles reference the upstream [Python official image](https://hub.docker.com/_/python); base image and operating-system components retain their own terms. The CI workflow references upstream [actions/checkout](https://github.com/actions/checkout) and [actions/setup-python](https://github.com/actions/setup-python) by historical commit pins. No upstream distributions, action code or built Docker image are bundled. Check exact upstream versions and applicable notices when obtaining them.

The excluded Wine exercise and its dataset are not part of this edition. No repository-wide open-source license is granted. See [provenance](provenance.md) for substantial ChatGPT assistance and the development context.
