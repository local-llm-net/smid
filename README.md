# Smid

Smid compiles a dedicated Qwen2.5 fine-tune into an immutable deployment
bundle specialized for one NVIDIA GPU SKU. The first product target is
Qwen2.5-7B on L4: exact output quality and one bundle that will feed both an
OpenAI-compatible native runtime and a vLLM-compatible adapter.

Smid is an active prototype, not a finished inference platform. The release
gate is deliberately narrow and falsifiable:

> Sustain at least **1.7x vLLM throughput** for the pinned batch-8 protocol on
> the same L4 host, with matched exact quality and complete run evidence.

The best retained exact batch-8 Smid row is 36.09 tok/s versus roughly 101.4
tok/s for vLLM (0.356x). That is useful progress over Smid's prior 33.54 tok/s,
but it is far from the product gate. Smid currently makes no performance claim.

## Why this niche

General runtimes must accept many models, shapes, adapters, and devices at run
time. Dedicated deployments know the checkpoint, fine-tune, workload envelope,
and hardware in advance. Smid spends offline time to normalize the graph,
analyze immutable weights, select exact implementations, generate kernels, and
package the result. The deployment surface stays small.

Smid is not trying to become a cross-hardware framework or a general model
compressor. Modularity lives behind a stable bundle boundary: the compiler can
gain model and GPU targets later without broadening the first launch promise.
See [strategy](docs/STRATEGY.md) for the researched positioning.

## Current state

- Safetensors ingestion, typed IR, analysis, selection, CUDA codegen, archive
  loading, serving, and cost-capped GPU campaigns are implemented.
- Exact L0–L3 validation has run on rented GPUs.
- A same-host Qwen2.5-7B/L4/vLLM L4 protocol exists and retains raw evidence.
- Split-K=8 improved Smid batch-8 throughput by about 7.6% over its retained
  single-pass row while preserving the measured quality score.
- Measured-window GPU-busy telemetry and fail-closed validation are implemented
  for Smid and vLLM. No retained paid run contains it yet, and Nsight time
  attribution is still the immediate blocker.
- The vLLM bundle adapter and design-partner packaging are launch milestones,
  not completed features.

[NOW](docs/NOW.md) contains the evidence table, open risks, and dated roadmap.

## Start here

Rust 1.97.1 is pinned in `rust-toolchain.toml`. CUDA is optional for local
checks and required for real GPU execution.

```bash
cargo xtask doctor
cargo xtask dev check
cargo xtask dev test --package smid-runtime
cargo xtask cache status
```

Operator commands accept an env file explicitly; nothing auto-sources secrets:

```bash
cp .env.example .env.local
cargo xtask doctor --env-file .env.local --online
cargo xtask storage ping --env-file .env.local
cargo xtask vast status --env-file .env.local
cargo xtask launch                         # dry-run only
cargo xtask launch --env-file .env.local --preflight
```

After a run, `cargo xtask storage fetch` retrieves its exact benchmark object
and `cargo xtask saturation validate --report <path>` rejects missing or sparse
GPU evidence.

A paid run additionally requires `--confirm-spend`. The campaign's hard cost
ceiling remains authoritative.

## Repository map

- `crates/` — compiler, runtime, storage, evaluation, and orchestration crates
- `xtask/` — canonical local and remote workflows
- `campaigns/` — immutable benchmark plans and acceptance gates
- `docs/` — maintained strategy, architecture, methodology, and operations
- `progress/runs/` — append-only paid-run evidence
- `progress/iterations/` — append-only engineering decisions and outcomes

The maintained documentation index is [docs/README.md](docs/README.md).
Historical plans were deleted from the working tree; Git history is the archive.

## Scope boundaries

Before the public preview, Smid does not promise AMD/CPU support, arbitrary
architectures, training, multi-tenant scheduling, speculative decoding,
unvalidated approximate algorithms, or broad OpenAI API parity. Those may be
future modules only after the L4 hypothesis survives its exact benchmark.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md). Performance changes require the
measurement discipline in [EVALUATION](docs/EVALUATION.md); paid experiments
require the safety workflow in
[GPU-OPERATIONS](docs/development/GPU-OPERATIONS.md).

## License

The final license has not been selected. Until it is, all rights are reserved;
see [LICENSE](LICENSE).
