# Architecture

Smid separates portable model understanding from target-specific execution.
The **root workspace** is the reusable surface; **`ops/`** is optional lab
automation ([ECOSYSTEM](ECOSYSTEM.md)).

```text
pinned HF checkpoint + workload contract
                 │
                 ▼
       ingest → typed normalized IR
                 │
                 ▼
      analysis → exact candidates/evidence
                 │
                 ▼
      selection → schedules + capabilities
                 │
                 ▼
       codegen → target payloads
                 │
                 ▼
 content-addressed `.smid` bundle
            ┌────┴────┐
            ▼         ▼
      Smid runtime   (planned adapters)
```

## Bundle contract

The `.smid` archive is the deployment boundary: metadata, tokenizer/chat
assets, graph and weights, selected schedules, target code, optional runtime
policy, content hashes, and capability manifests. Readers fail closed on
unsupported schema or missing capabilities. A changed byte is a new artifact.

## Crate ownership (root workspace)

| Layer | Crates | Responsibility |
|---|---|---|
| representation | `smid-ir`, `smid-ingest`, `smid-cache` | graph, tensors, archives, identity |
| decisions | `smid-analysis`, `smid-algorithms`, `smid-selection` | evidence, exact candidates |
| targets | `smid-codegen-cuda`, `smid-codegen-cpu` | generated payloads |
| execution | `smid-runtime` | load, schedule, serve |
| proof | `smid-eval`, `smid-bench`, `smid-component-tests` | tags, evidence, paired checks |

## Lab ownership (`ops/` workspace)

| Crates | Responsibility |
|---|---|
| `smid-storage`, `smid-orchestrate`, `vastai-client`, `smid-lab`, `xtask` | object store, campaigns, providers, paid reproduction CLI |

Do not document lab crates as the ecosystem API.

## Invariants

- Selected algorithms need an executable lowering; no silent fallback.
- Approximate candidates stay off unless an error budget is declared.
- Target identity includes SKU, workload, model revision, bundle/policy hashes,
  and source revision.
- Optional paid jobs keep per-job/session ceilings and explicit confirmation.
