# Requirements traceability

The following summarizes accepted historical engineering scope and separately identifies the selected public-edition regression evidence.

| Package | Historical disposition | Scope |
|---|---|---|
| WP-01 | Complete | Foundations and planning; supporting CSV example |
| WP-02 | Complete within accepted scope | Acquisition, quality, provenance and forecasting eligibility |
| WP-03 | Qualified closeout on November 24, 2026; subsequent V9 operational revalidation accepted December 7 | Historical held-out results, qualified scientific interpretation; private operational system excluded |
| WP-04 | Complete | Local synthetic serving, Docker, CI and offline pipeline |
| WP-05 | Complete, 12/12 requirements accepted | Monitoring, documentation, integrated regression and qualified closeout |
| Phase A | Complete, 8/8 milestones | Separate operational remediation and revalidation; see operational assurance |

## WP-05 requirements

| ID | Requirement | Selected implementation or documentation |
|---|---|---|
| MON-01 | Operational measurements | `grid_demand/operational_monitoring.py`; opt-in adapters |
| MON-02 | Structured diagnostics and correlation | `grid_demand/operational_monitoring.py` |
| MON-03 | Failure classification and disclosure protection | `tests/test_operational_monitoring.py` |
| MON-04 | Input quality | `grid_demand/data_quality_monitoring.py` |
| MON-05 | Output integrity | `grid_demand/forecast_output_monitoring.py` |
| MON-06 | Distribution diagnostics | `grid_demand/distribution_monitoring.py` (descriptive only) |
| MON-07 | Performance calculation | `grid_demand/performance_monitoring.py` (separate from WP-03) |
| REP-01 | Execution and artifact traceability | [Reproducibility](reproducibility.md) |
| REP-02 | Reproducibility | [Operating guide](local-operating-guide.md), historical deterministic results |
| DOC-01 | Documentation and traceability | README and docs |
| INT-01 | Integrated verification | Historical combined 338-pass regression; separate selected public-edition 542-pass regression |
| CLS-01 | Final project acceptance | Historical qualified closeout and subsequent remediation |

## WP-04 requirements

| ID | Requirement | Selected implementation or historical basis |
|---|---|---|
| INT-01 | Infrastructure and architecture | [System architecture](system-architecture.md) |
| INT-02 | Synthetic inference and API | `forecast_api/`, serving modules |
| INT-03 | Packaging and build identity | Forecast Dockerfile and context preparation |
| INT-04 | Local container runtime | Historical restricted synthetic runtime |
| INT-05 | Local CI | `scripts/run_ci_checks.py` |
| INT-06 | Workflow syntax and fingerprint | Historical static validation; this edition uses manual dispatch |
| INT-07 | Pipeline orchestration | Pipeline modules and CLI |
| INT-08 | Combined native regression | Historical WP-04.5D.3 |
| INT-09 | Evidence preservation | Private historical records retained |
| INT-10 | Consolidated documentation | Historical acceptance and selected documentation |

WP-04 and WP-05 identifiers belong to different namespaces. Historical records are kept privately; the private evidence register is excluded. This historical matrix does not imply complete runtime coverage, hosted CI or a new genuine evaluation for the selected edition.

## Public-edition verification

Candidate 001 completed the selected native synthetic regression on December 8, 2026: 22 of 33 retained modules, 548 cases, 542 passed, 6 skipped, 0 failures and 0 errors. All 100 candidate file fingerprints were verified before and after the run. The six skips were host symbolic-link creation limitations. Candidate 002 differs only in three documentation files; no executable source, test, or configuration changed. No new runtime execution was performed for Candidate 002. See [Reproducibility](reproducibility.md) for the exact selected module list and limitations.
