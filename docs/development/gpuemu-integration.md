# gpuemu integration for smid — design note

**Status:** DRAFT — analysis preserved for a decision (2026-06-24). No build
started. This note records the smid-side integration surface, a ranked set of
gpuemu updates with effort/impact/risk, and a phased adoption plan. It is the
artefact requested to defer the "which direction next" choice with the analysis
intact.

**What gpuemu is.** [Skelf-Research/gpuemu](https://github.com/Skelf-Research/gpuemu)
is a **kernel-correctness validation harness**, not a GPU hardware emulator.
It replaces the one-line `torch.allclose` (one shape, one dtype, one seed) with
an operator-domain-aware regime: an **fp64 CPU reference oracle**,
**op-schema-aware fuzzing** (boundary / regular / adversarial value
distributions), **per-op calibrated tolerances** (a p95-of-controls × 1.5
envelope fit per op and dtype), **static PTX/SASS lint** (register pressure,
spills, instruction-count diffs), and **reproducible xorshift128+ RNG**
(bit-identical in Rust and Python, so every failure replays byte-for-byte from
its seed on any machine). Research backing: the four-paper program at
[arxiv 2606.20128](https://arxiv.org/html/2606.20128v1); the 26-op corpus at
[sarkar-dipankar/gpuemu-corpus](https://github.com/sarkar-dipankar/gpuemu-corpus).

**The load-bearing caveat.** gpuemu does **not execute your kernel**. In its
client-side mode the author supplies a `run_op` callable that runs the kernel
(on a GPU, or whatever the author has); gpuemu generates fuzzed inputs, calls
`run_op`, and compares the output to its fp64 oracle with calibrated
tolerances. Only the optional artifact/lint step needs a GPU. So gpuemu does
**not, by itself, remove smid's vast.ai dependency for kernel execution** — the
CUDA kernel still has to run somewhere. It removes the dependency only once it
can *itself* run the kernel on CPU (see update #1).

## Two distinct value paths

- **Path A — validation *quality* on the same GPU execution.** Replace smid's
  single-input / f32-reference / fixed-tolerance L1 comparison with gpuemu's
  fuzzed / fp64-oracle / calibrated-tolerance regime. Same vast.ai box runs
  the kernel; the *correctness coverage* jumps (65% → 82% bug recall per the
  research). Catches the dormant bug classes smid has already shipped.
- **Path B — local, $0, sub-second L1 iteration.** A functional PTX
  interpreter in gpuemu executes smid's emitted PTX on CPU. Then L1 validation
  needs no GPU at all — the kernel-fix round-trip collapses from ~$0.003 + ~2
  min provisioning to ~$0 + seconds. This is the strategic prize and the only
  path that actually meets CLAUDE.md goal #3 (sub-$0.25 round-trip → ~$0).

## smid-side integration surface (the facts)

- **L1 harness** — `crates/smid-component-tests/src/l1.rs`. Cases today:
  `MatMul`×4, `RMSNorm`, `RoPE`, `SiLU`, `GELU` (elementwise), `Softmax`,
  `Attention` (flash + device K/V cache), and `fused-matmul-silu`×2 (the
  re-enabled `(MatMul, Elementwise)` fusion). Each case builds a module, runs
  the CPU reference and the CUDA engine, and compares. **Single fixed input +
  one seed per case**; tolerances `RMSNorm`/`RoPE`/`Elementwise` 1e-5,
  `Softmax` 1e-4/1e-3, `Attention` 1e-3 (GPU transcendentals within ~1e-5).
- **Reference** — smid ships its own CPU reference (`reference::rms_norm_f32`,
  `reference::matmul_f32`, …) at **f32**. gpuemu's fp64 oracle is strictly
  better for the ops it covers.
- **PTX emission** — `crates/smid-codegen-cuda/src/kernels.rs` emits per-node
  `smid_kernel_<id>` (`MatMul`/`RMSNorm`/`RoPE`/`Elementwise`/`Softmax`/
  `Attention`/`Gather`/`KV-write`); `crates/smid-codegen-cuda/src/fused_kernels.rs`
  emits `smid_fused_<head>` (fused MatMul+epilogue). The runtime loads every
  symbol via cudarc.
- **Runtime launch** — `crates/smid-runtime/src/engine.rs` `exec_*_dev`
  GPU-launches via cudarc (`LaunchAsync`, `LaunchConfig`). `exec_fused_dev`
  launches the fused kernel under `SMID_FUSED_MATMUL=1` +
  `SMID_DEVICE_ACTIVATIONS=1`; the flag-off path is the bit-identical CPU
  baseline (336 tests).
- **Failure capture / replay** — `reproducer.json` + `weights.bin` →
  `smid replay` offline (CLAUDE.md goal #2: every failure captures enough
  state to fix offline, no GPU re-run). L1 onstart also uploads the per-case
  `engine target=Cuda kernels_loaded=1` and `fused fired` tracing markers.
- **Where the cost is** — every L1/L2 GPU validation provisions a vast.ai spot
  (~$0.003–0.30, ~2 min provisioning) because there is no GPU locally. The
  binary must be built inside `rust:1.85-bullseye` (glibc 2.30 ≤ every target
  image; a native host build on glibc 2.39 won't load on the ubuntu-22.04 box —
  learned 2026-06-23, run dfababb1).

## What gpuemu gives smid as-is

- **Better oracle** (fp64 vs smid f32).
- **Op-schema fuzzing** catches exactly the bug classes gpuemu targets — and
  smid has shipped dormant variants of *all* of them this phase:
  - tail-mask / partial-tile edge cases → the **RMSNorm single-element
    `sum_sq` reduction** bug;
  - shape-dependent indexing → the **fused-matmul `W`-indexing** (transposed
    product, `b[kk*n+col]` vs `b[col*k+kk]`) bug;
  - missing normalisation → the **`emit_norm_kernel` LayerNorm-vs-RMSNorm**
    (mean-subtraction) bug;
  - online-softmax rescale / accumulator-scale → relevant to smid's
    flash-attention + matmul fusion.
- **Per-op calibrated tolerances** (p95×1.5) avoid both false-negatives (bugs
  passing a fixed tol) and false-positives.
- **Reproducible xorshift128+** replay is lighter than `reproducer.json` +
  `weights.bin`.
- **PTX/SASS static lint** is a **fusion perf-regression gate smid lacks**.
  The megakernel thesis depends on a fused kernel not spilling registers; a
  fused kernel that spills can be slower than unfused, and nothing in smid
  checks that today.

## What gpuemu does *not* give smid as-is

It does not execute the kernel, so smid still needs a GPU (vast.ai) for the
`run_op` step. The "no GPU locally" pain and the per-iteration spend +
provisioning latency remain until update #1 lands.

## The six updates (effort / impact / risk)

| # | Update | Effort | Impact | Risk | Depends on |
|---|-------|--------|--------|------|------------|
| 1 | **Functional PTX interpreter** — execute smid's emitted PTX on CPU (correct, not cycle-accurate); extends gpuemu's existing PTX parser (used for lint). | HIGH | **TRANSFORMATIVE** (local $0 sub-second L1; escapes vast.ai for kernel validation; enables a tight edit-PTX / validate inner loop) | MEDIUM — must match cudarc/CUDA semantics exactly or it false-fails; **WMMA `m16n8k16` tensor-core semantics are the hard part**. Scope to smid's emitted subset first (WMMA, shared-mem tiling, reductions, `rsqrtf`/`expf`/`tanhf`, integer index math). | existing PTX parser |
| 2 | **Rust-native `run_op` client** — expose a client lib (`gpuemu::Client::fuzz_op_client_side(op, \|inputs\| …)`), reusing the existing Rust daemon; today the API is Python/torch only. | LOW–MED | HIGH — lets smid call gpuemu from its existing Rust L1 harness, no Python/torch bridge. The enabling glue for #1 and #4. | LOW | — |
| 3 | **Transformer-inference op schemas** — add `RoPE`, `RMSNorm` (not LayerNorm), fused `MatMul+epilogue` (MatMul→SiLU/GELU), and device `K/V-cache attention` to the op corpus. | MED (4 schemas + fp64 refs; RoPE/RMSNorm simple; fused-matmul+epilogue + KV-cache attention are the work) | HIGH — covers smid's full L1 op set; serves any transformer inference engine. | LOW (references well-defined). | — |
| 4 | **AOT-compiler input mode** — accept raw PTX / compiled artifact + op schema; gpuemu drives fuzzing + oracle; the kernel runs via #1's interpreter *or* a user-supplied runner. | MED | MED–HIGH — fits smid + TVM / MLCO / other AOT compilers, broadens gpuemu beyond torch. | LOW | #2 |
| 5 | **Fused-kernel tolerance class** — account for error compounding across fused ops and bf16/fp16 tensor-core accumulation vs fp32. Calibrate against smid's fused kernels. | LOW–MED | MED — prevents false-positives on smid's legitimately-lower-precision fused kernels (without it gpuemu flags bf16 fused matmul as buggy). | LOW | #3 |
| 6 | **Replay-format bridge** — gpuemu seed-failure → smid `reproducer.json` (or smid adopts gpuemu seed replay outright). | LOW | LOW–MED — one debug workflow, not two; aligns with smid's existing `smid replay` loop. | LOW | — |

## Phased adoption plan

- **Phase 0 — dogfood the existing PTX lint (no gpuemu change).** Emit PTX for
  an unfused module and its `(MatMul, Elementwise)`-fused counterpart, diff the
  register-pressure / spill / instruction-count reports. If the fused kernel
  spills more, that's a real perf-regression signal on the fusion workstream.
  Cheapest possible experiment; validates that the lint is useful before any
  build.
- **Phase 1 — #2 (Rust client) + #3 (transformer op schemas).** smid's L1
  harness gains a "gpuemu mode": for each case, call gpuemu to fuzz inputs
  (boundary/regular/adversarial), run each on the GPU (vast.ai, via the
  existing `exec_*_dev`), compare against gpuemu's fp64 oracle with calibrated
  tolerances. **Same GPU execution, far stronger coverage.** Catches the
  dormant-bug class going forward.
- **Phase 2 — #5 (fused tolerance class) + #6 (replay bridge).** Make Phase 1
  not cry wolf on fused/bf16 kernels, and drop failures into smid's existing
  offline replay loop.
- **Phase 3 — #1 (functional PTX interpreter) + #4 (AOT input mode).** The
  strategic upgrade: smid feeds emitted PTX directly; gpuemu interprets on CPU;
  L1 validation goes local / $0 / sub-second. Phase 1 has already dogfooded the
  op schemas this interpreter needs.

Phases 1–2 are low-risk and independently shippable. Phase 3 is the strategic
build; Phase 1 dogfoods the schemas it relies on.

## Open questions / decisions deferred

- **Corpus overlap.** Does gpuemu's existing 26-op corpus already cover
  smid's `matmul`/`softmax`/`attention`/`layernorm` closely enough that Phase 1
  only needs `RoPE`/`RMSNorm`/`fused-matmul+epilogue`/`KV-cache` added, or are
  there dtype / stride-convention mismatches to reconcile first? Confirm
  against `gpuemu-corpus`.
- **WMMA semantics in the interpreter (#1).** smid's matmul uses `m16n8k16`
  WMMA with bf16/fp16 inputs and fp32 accumulate. The interpreter must
  bit-match cudarc's launch — the hard part of #1. Scope #1 to smid's WMMA
  idioms first; generalise later.
- **License / deps.** gpuemu is MIT/Apache-2.0 — compatible with smid. Its
  NNG (IPC) + sled (failure storage) deps are fine to pull in transitively.

## Pointers

- Repo: https://github.com/Skelf-Research/gpuemu
- Docs: https://docs.skelfresearch.com/gpuemu
- Corpus: https://github.com/sarkar-dipankar/gpuemu-corpus
- Paper: https://arxiv.org/html/2606.20128v1