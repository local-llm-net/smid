# Architecture

Smid is a research testbed ([GOALS](GOALS.md)). It separates portable model
understanding from target-specific execution and runtime integration.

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
       codegen → L4 payloads
                 │
                 ▼
 content-addressed deployment bundle
            ┌────┴────┐
            ▼         ▼
      Smid native   vLLM adapter
```

## Bundle contract

The `.smid` bundle is the product boundary. It contains versioned metadata,
tokenizer/chat assets, normalized graph and weights, selected schedules,
target code, runtime policies, content hashes, and declared adapter
capabilities. Readers fail closed on unsupported schema versions or missing
capabilities. Payloads are immutable; a changed byte produces a new artifact
key.

The native runtime consumes the archive and fails closed on missing schema-v1
capability manifests. The shared manifest now exists in `.smid`; the vLLM
adapter that reads it is still unfinished research. Documentation must say
“planned dual adapter,” not imply vLLM compatibility today. Smid itself is an
experimental open-source prototype, not a finished serving product.

## Crate ownership

| Layer | Crates | Responsibility |
|---|---|---|
| representation | `smid-ir`, `smid-ingest`, `smid-cache` | canonical graph, tensors, archives, content identity |
| decisions | `smid-analysis`, `smid-algorithms`, `smid-selection` | evidence, legal candidates, exact policy selection |
| targets | `smid-codegen-cuda`, `smid-codegen-cpu` | generated target payloads; CUDA/L4 is the launch path |
| execution | `smid-runtime` | archive loading, scheduling, KV state, kernels, serving |
| proof | `smid-component-tests`, `smid-bench`, `smid-eval` | layer checks, paired benchmarks, quality |
| operations | `smid-storage`, `smid-orchestrate`, `vastai-client`, `smid-cli`, `xtask` | artifacts, campaigns, provider safety, operator UX |

The retired `smid-dispatcher` crate was removed from the tree; Git history is
the archive. Optional paid L4 reproduction uses `smid-orchestrate` plus the
Vast provider in `smid-cli`.

The CPU crate remains a test/reference surface; it is not a launch target.

## Invariants

- A selected algorithm must have an executable lowering; no silent fallback.
- Approximate candidates are disabled unless the caller declares an error
  budget and the evaluation protocol accepts it.
- Target identity includes GPU SKU, relevant CUDA/runtime versions, workload,
  model revision, bundle hash, policy hash, and source revision.
- Paid jobs have per-job and per-session ceilings and a separate confirmation.
- Provider calls live behind typed clients; scripts do not construct API URLs.
- Remote artifacts and local HF inputs are content/revision pinned.

## Extending Smid

A new architecture adds ingestion/normalization and capability tests. A new GPU
adds target properties, legal lowerings, and paired evidence. A new adapter
reads the existing capability manifest. None of these should add an alternate
artifact format or bypass selection. This is how Smid stays modular without
turning its launch promise into a platform matrix.
