# Architecture

Smid separates portable model understanding from target-specific execution.
**Default packages** are the reusable ecosystem surface; **`ops/`** packages
are optional lab automation ([ECOSYSTEM](ECOSYSTEM.md)).

```text
pinned HF checkpoint + workload contract
                 │
                 ▼
       ingest → typed normalized IR
                 │
                 ▼
      analysis → exact candidates / evidence
                 │
                 ▼
      selection → schedules + capabilities
                 │
                 ▼
       codegen → target payloads
                 │
                 ▼
 content-addressed `.smid` bundle
                 │
                 ▼
           Smid runtime
        (planned adapters)
```

## Bundle contract

The `.smid` archive is the deployment boundary: metadata, tokenizer / chat
assets, graph and weights, selected schedules, target code, optional runtime
policy, content hashes, and capability manifests. Readers fail closed on
unsupported schema or missing capabilities. A changed byte is a new artifact.

The native runtime consumes the archive and requires a schema-v1 capability
manifest that declares `native-openai`. A shared manifest shape for a vLLM
adapter exists; the adapter consumer is unfinished research. Say “planned
dual adapter,” not “vLLM-compatible today.”

## Crate ownership (default members)

| Layer | Crates | Responsibility |
|---|---|---|
| representation | `smid-ir`, `smid-ingest`, `smid-cache` | graph, tensors, archives, identity |
| decisions | `smid-analysis`, `smid-algorithms`, `smid-selection` | evidence, exact candidates |
| targets | `smid-codegen-cuda`, `smid-codegen-cpu` | generated payloads |
| execution | `smid-runtime` | load, schedule, serve |
| proof | `smid-eval`, `smid-bench`, `smid-component-tests` | tags, evidence, paired checks |

CPU codegen is a reference / test surface, not a product target.

## Lab packages (`ops/`, opt-in)

| Packages | Responsibility |
|---|---|
| `smid-storage`, `smid-orchestrate`, `vastai-client`, `smid-lab`, `xtask` | object store, campaigns, providers, paid reproduction CLI |

These remain Cargo workspace members but are **not** `default-members`. Do not
document them as the ecosystem API ([ADR 0019](adr/0019-library-ops-split.md)).

## Invariants

- Selected algorithms need an executable lowering; no silent fallback.
- Approximate candidates stay off unless an error budget is declared.
- Target identity includes SKU, workload, model revision, bundle / policy
  hashes, and source revision.
- Optional paid jobs keep per-job / session ceilings and explicit confirmation.

## Runtime HTTP Error Contract

Every non-2xx response from `smid-runtime` returns `application/json` with the OpenAI-style envelope:

```json
{
  "error": {
    "message": "human-readable description",
    "type": "invalid_request_error",
    "param": null,
    "code": null
  }
}
```

Stable `error.type` values:

| `error.type` | Status | Meaning |
| --- | --- | --- |
| `invalid_request_error` | `400` | Malformed JSON, missing/invalid fields, or unsupported request shape (including extractor rejections). |
| `model_input_error` | `400` | Chat-template rendering (e.g. `raise_exception`), prompt tokenization, or stop-string tokenization failure for the request. |
| `context_length_exceeded` | `400` | Prompt tokens plus requested completion budget exceed the model context limit. |
| `model_not_found` | `404` | Requested `model` does not match the loaded model id. |
| `not_found` | `404` | Unknown HTTP route. |
| `server_overloaded` | `429` | Admission queue is full (`Retry-After: 1`). |
