# Ecosystem utility

Code is cheap. The durable contribution is a set of **opinions** other systems
can reuse or argue with.

## Opinions this repository is willing to defend

1. **Exactness is a first-class axis.** “Faster” that changes tokens is a
   different product. Approximation needs an explicit budget
   (`smid-selection`, `smid-eval`).
2. **Specialize offline for a known deployment.** Stable weights, shapes, and
   a GPU SKU justify ahead-of-time analysis and codegen (`smid-analysis`,
   `smid-codegen-cuda`, `.smid` archives in `smid-ir`).
3. **Artifacts must be auditable.** Content-addressed bundles and fail-closed
   capability manifests beat mutable directories (`smid-ir` binary format).
4. **Measure before inventing kernels.** Paired same-host protocols and
   attribution gates beat folklore (`smid-bench`, [OPTIMIZATION](OPTIMIZATION.md)).
5. **Negative results are part of the interface.** The L4/1.7× thesis failed
   at ≈0.356×; that number stays public ([STATUS](STATUS.md)).

## Crates meant for reuse

| Crate | Utility |
|---|---|
| `smid-ir` | Typed IR + immutable `.smid` archive schema |
| `smid-ingest` | Safetensors → IR normalization |
| `smid-algorithms` / `smid-selection` | Exact-only candidate sets and selection |
| `smid-analysis` | Weight/structure evidence for offline decisions |
| `smid-codegen-cuda` | Target payloads for a known SM |
| `smid-runtime` | Load bundle, schedule, serve OpenAI-compatible HTTP |
| `smid-eval` | Quality checks, component tags, replayable mismatch evidence |
| `smid-bench` | Paired throughput/quality harness pieces |

These are the default workspace members. Depend on them directly; do not take a
dependency on `ops/` crates unless you want the paid lab harness.

## What is deliberately not the ecosystem pitch

- A faster drop-in replacement for vLLM (falsified on the retained protocol)
- A multi-backend compiler product
- Managed inference, sales engineering, or SLA support
- The Vast/Hetzner orchestrator — that is optional lab machinery under `ops/`

## How to engage

- **Library consumer:** add path/git deps on the crates above; read
  [ARCHITECTURE](ARCHITECTURE.md).
- **Protocol experimenter:** use `smid-bench` / `smid-eval` and keep paired
  evidence.
- **Paid reproduction:** enter `ops/` and read `ops/README.md`.
