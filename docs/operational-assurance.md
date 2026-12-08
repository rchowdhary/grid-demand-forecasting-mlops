# Historical operational assurance: V9 revalidation

This document describes the separately accepted private operational implementation. The exact implementation, private authorization records, keys, model, protected data and raw audit outputs are not included in this edition. The public synthetic pipeline is a different execution path.

## Problem and remediation

Three historical genuine attempts ended without final signed operational acceptance. The third produced genuine prediction and evaluation artifacts, but final custodian runtime verification stopped on an unresolved cryptography module wrapper. These attempts were permanently terminated; none was resumed or retrospectively declared successful. A new controlled V9 candidate underwent focused synthetic verification, runtime compatibility observations and separately authorized single-use genuine revalidation. No scientific model selection or tuning was reopened.

## Assurance architecture

```mermaid
flowchart TD
  H[Historical input and frozen protocol] --> G[Single-use authorization]
  G --> P[Separate producer process]
  P --> C[Committed outputs]
  C --> A[Separate independent audit process]
  A --> R[Final runtime reconciliation]
  R --> S[Signed audit acceptance]
```

The private implementation separated issuer, custodian, producer and auditor roles, bound authorized inputs and outputs to SHA-256, used Ed25519 signatures and an ordered custody ledger, and checked runtime identities. The independent auditor verified the committed output evidence without loading the model or issuing predictions. A controller accounted for the process tree, and the final custodian runtime report was included in signed acceptance. Runtime verification was revised to account for specific structural module wrappers and reviewed native origins rather than accepting unknown entries indiscriminately.

## Accepted observations

| Evidence | Historical result |
|---|---|
| Focused V9 verification | 62/62 (57 unit/synthetic, 5 integration) |
| Native observations and interactive compatibility | Six observations and three scenarios accepted separately |
| Single genuine V9 invocation | Exit 0, about 939.235 s, no timeout, eight accounted processes, zero active at closeout |
| Custody chain | Six ordered events from historical input acceptance to final audit acceptance |
| New operational signatures | Five independently verified; earlier freeze signature remained valid |
| Signed output bindings | 24/24, 7,890,875 logical bytes |
| Independent auditor | 975 reporting groups |
| Genuine model operations | One frozen estimator load, one prediction call, zero fits or tuning, no retries |
| Final acceptance | All twelve A.8 criteria accepted |

The producer's corresponding 975-group completion was inferred from the required successful source condition and result, rather than directly logged as a count. Eight of the 24 committed outputs were exported in full for the final evidence assessment; sixteen were verified natively and reconciled with signed pins, not independently reread in full. Final runtime checks accounted for 2,114 Python module and 365 native entries across three role reports, with zero unknown native entries in those accepted observations.

## Limitations

- Separate process identities and role keys do not establish independent human custody: this was a single-operator, trusted-host educational exercise.
- Point-in-time module/file observations are not continuous loaded-memory attestation or OS sandbox isolation.
- Hashes, signatures and custody records establish scoped integrity and binding, not universal resistance to host compromise or power loss.
- No new unseen test set or independent second prediction was produced. Aggregate historical results were reproduced exactly; original historical real-time data availability is not established.
- The exact private V9 operational execution is not reproducible from the published subset alone. No genuine execution or authority is conveyed by this document.
