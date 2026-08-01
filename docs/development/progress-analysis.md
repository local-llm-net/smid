# Progress Analysis — Research ↔ Reality Map

A deep, honest snapshot of where smid stands: what the research thesis claims,
what has actually been *proven* on real silicon, what is built-but-unvalidated,
and what is still scaffold. Written 2026-06-26.

This is the companion to [failure-catalog.md](failure-catalog.md) (the
*how we got here*) and the day-to-day [autonomous-loop.md](autonomous-loop.md)
(the *how we work*). Where those are operational, this one is evaluative — it
exists to keep the gap between the pitch and the proof legible.

> **The one-sentence summary.** The exact-equivalent lane (ingest → IR →
> weight-specialized fused tensor-core kernels → runtime) is real and validated
> through L3 on real GPUs; the *moat* the vision designates as the whole point —
> algorithmic substitution under calibrated error budgets — is built as scaffold
> with an honesty framework but **zero empirical validation**, and even the
> modest Phase-1 "1.5–2× at exact quality" claim rests on an L4 benchmark that
> has **never once produced a clean measurement** across 11 paid attempts.

---

## 1. The thesis, stated plainly

From [`docs/00-vision.md`](../00-vision.md): general-purpose inference engines
pay a generality tax — "**3–5× more dollars per million tokens than the hardware
can deliver** for a known-fixed model." For a *deployed* model four things are
fixed (shapes, weights, hardware) and one is unbounded (compile budget). smid is
the AOT compiler that takes all four seriously.

The vision names four shifts, and is **emphatic about which is the moat**:

| # | Shift | Vision's framing |
|---|---|---|
| 1 | Weights stop being opaque | offline per-tile sensitivity map + error budgets |
| 2 | **Algorithms stop being unique** | **"Algorithmic substitution under calibrated error budgets is what closes the cost-per-token gap. This is the headline capability — not weight specialization, not megakernel fusion."** |
| 3 | Kernels stop being separate | megakernel fusion, weights baked in as constants |
| 4 | The output is a binary | one `.smid` + thin Rust runtime, OpenAI-compatible |

The success ladder (vision §"what done looks like"):

| Version | Month | Bar | Comparator |
|---|---|---|---|
| v0.1 | 3 | match TRT-LLM ±10% at exact quality | (Phase 0) |
| **v0.2** | **6** | **1.5–2× over TRT-LLM at exact quality** | **(Phase 1 — current)** |
| v0.3 | 9 | 3× over TRT-LLM at <1% MMLU drop | (Phase 2 — the moat) |
| v0.4 | 12 | 5× over llama.cpp on Granite Rapids | (Phase 3) |
| v1.0 | 18 | GA | — |

Two honesty notes the vision itself makes, load-bearing for everything below:
- **TRT-LLM is the *aspirational* comparator.** In practice the benchmark runs
  against **vLLM + SGLang**, because TRT-LLM's engine-build step is heavyweight.
  (This is exactly what pivot A enforced — TRT-LLM is deferred.)
- The moat (#2) is the *only* differentiator vs. a good exact engine. Shifts 1,
  3, 4 are "free wins" that any sufficiently determined team could match; the
  approximation composer is "what no one has built productionally."

---

## 2. Technique-by-technique reality

Status is cross-referenced from the phase docs and verified against live code
where it matters. Legend: ✅ implemented & validated · 🟡 implemented, not
validated on silicon · 🟠 scaffold / registered-but-disabled · ⚪ catalog only.

### The exact lane (the "free wins" — Phase 1)

| Technique | Status | Note |
|---|---|---|
| Ingest → IR (Llama/Mistral/Qwen2/3/Phi-3/Gemma-1/2/3 text, RoPE, sliding-window) | 🟡 | Llama 3.1/3.3 scaled RoPE, Mistral window, Qwen biases/QK Norm, Phi fused layouts/LongRoPE, canonical Gemma 1 two-norm blocks, Gemma 2 policy, and Gemma 3 dual-base linear RoPE plus six-layer policy execute locally/on emitted CUDA; real-checkpoint/silicon matrix remains |
| Weight-structure analysis (low-rank/sparse/outlier per tile) | ✅ | content-addressed by weight hash |
| Constant-folded weight-specialized matmul | ✅ | the core Phase-1 kernel |
| Megakernel fusion (transformer block → one kernel) | ✅ | validated at L1 |
| Tensor-core paths (fp16/bf16 WMMA) | ✅ | the **real** throughput path (see §4) |
| Continuous batching + HTTP server | ✅ | L3 serve+probe passes |
| Tile-shape autotuner | 🟠 | **telemetry-only — not wired into emitted kernels** (§4) |
| cuBLASLt backend selection | 🟠 | **dead code — no runtime call site** (§4) |

### The approximation lane (the moat — Phase 2)

Of the ~6 headline *approximate* algorithms that are the actual differentiator,
**3 are hard-disabled** (`can_apply: false`) pending empirical validation, and the
rest are scaffold or decode-only-restricted:

| Algorithm | Status | Why |
|---|---|---|
| Maddness LUT matmul | 🟠 `can_apply:false` | no published GPU kernel; authors CPU-only |
| Performer (linear attention) | 🟠 `can_apply:false` | documented causal-LM accuracy degradation |
| Polynomial softmax (PolySketch) | 🟠 `can_apply:false` | unvalidated in the literature |
| PQ LUT matmul | 🟠 restricted | applicability capped at `m≤4` decode-only; codegen scaffold |
| Linformer | ⚪ excluded | cannot handle causal decoding |
| LSH attention (Reformer) | 🟠 | non-differentiable hashing, no formal error guarantee |
| Sparse+low-rank fused codegen | 🟠 | decomposition recorded; not fused into megakernel |
| Approximate top-k / inverse-sqrt | 🟠/⚪ | registered or catalog-only |

The supporting machinery is itself scaffold: `run_calibration()` "produces
synthetic placeholder outputs," `analyze()` "returns an empty SensitivityMap,"
and the benchmark harness v2 is "still synthetic formulas. No dose-response
curves from real measurements." **The moat is a design with an honesty
framework, not a measured result.**

### The honesty framework (this part *is* real and serious)

The most intellectually serious piece of the design — three layers that keep an
unvalidated algorithm from silently corrupting output:

1. **`can_apply: false` gating** — an algorithm with no empirical error proof is
   structurally barred from selection.
2. **Error-model honesty test** — "an algorithm that lies about its error
   invalidates the per-tile budget." A CI random-perturbation harness is meant to
   reject any algorithm whose measured error exceeds its declared error. (The
   mechanism exists; it has not been run against real data.)
3. **Opt-in escape hatch** — `Context::allow_unvalidated_approx` /
   `smid compile --experimental-approx` to deliberately enable gated algorithms,
   keeping the default safe.

---

## 3. Phase status (with the honest self-diagnosis)

| Phase | Headline | Bar | Status |
|---|---|---|---|
| 0 Foundation | pipeline compiles e2e | tests green, round-trip works | **MET** — scaffold delivered |
| **1 Exact spec** | smid vs TRT-LLM | 1.5–2× at exact quality | **PARTIAL ≈95%** — L0–L3 validated live; **L4 open** |
| 2 Approximation | smid vs TRT-LLM <1% MMLU | 3× | **NOT MET** — moat scaffold; empty sensitivity map; blocked on Phase 1 |
| 3 CPU target | smid vs llama.cpp | 5× | **PARTIAL** — codegen done; silicon burn-in pending |
| 4 LoRA + prod | tenant deployment | 1+ paying customer | **NOT STARTED** — "nearly all scaffolding or `todo!()`" |
| 5 GA | GA | release + SLA | not started |
| 6+ | MoE/SSM/new SKUs | coverage | not started |

The roadmap docs are candid to a fault — Phase 2 is labeled "**PREMATURELY
SEEDED (~25%)**," Phase 4 "**actual code is nearly all scaffolding or
`todo!()`**." The dependency chain they draw is the crux: **the entire
approximation lane (the moat) is blocked on Phase 1 producing real forward passes
from real checkpoints** — "until Phase 1's runtime produces non-placeholder
tokens from real safetensors, Phase 2's work is structural scaffold without
empirical grounding."

So Phase 1 is not just "the current phase" — it is the **keystone**. Nothing
about the differentiating thesis can be measured until it closes, and it closes
at L4.

---

## 4. What's actually proven about throughput (the load-bearing detail)

This is the single most important technical finding for reading the L4 risk
correctly, **verified against live code** (not just docs):

- The runtime `KernelEntry` enum (`smid-runtime/src/engine.rs:15`) has only
  `Cuda` / `Cpu` / `Stub` — **no `CublasLt` variant**. `select_backend` /
  `MatmulBackend::CublasLt` have **zero references** anywhere in `smid-runtime`
  or `smid-cli`. The cuBLASLt "backend selection" is dead code.
- The autotune **tile-shape DB** is consulted at compile time only to emit a
  `tracing::info!` line + a counter; the returned config is **never passed to the
  emitter**. A hit vs. miss changes a log line, nothing that runs.
- The **real** matmul path is emitted by the runtime JIT when
  `SMID_BF16_MATMUL=1`: single-row decode uses a warp-cooperative
  `smid_kernel_<id>_gemv`; eight output warps share each 256-value F32
  activation tile while reading their BF16 weight rows contiguously. For
  pair-aligned hidden widths, `SMID_PACKED_BF16_GEMV=1` selects a separately
  emitted companion that loads adjacent BF16 weights as `__nv_bfloat162` while
  retaining F32 activations and accumulation. The same gated companion now
  covers fused MatMul→pointwise epilogues, shared-input Q/K/V projections, and
  the nested QKV fallback used beside RoPE-attention, so validated promotion
  reaches the real Llama/Mistral/Qwen/Gemma decode graphs rather than only
  standalone projections. It remains opt-in because the
  pair-per-lane assignment changes reduction order and therefore requires
  numerical and performance confidence on both Ada and Hopper before becoming
  the default. The
  exact-quality M>8 fallback uses a 16×16-thread shared-memory SIMT GEMM that
  computes a 32×32 output tile with F32 activations and BF16 weights; the
  same exact GEMV/tiled paths now have fused MatMul→SiLU and MatMul→Bias
  companions, avoiding an intermediate global write and epilogue launch
  without enabling activation rounding. Dense Llama/Mistral/Qwen/Gemma IR
  schedules each independent `up_proj` after the gate activation, so the
  gate MatMul→SiLU/GELU pair is adjacent and the fusion exists in real model
  graphs rather than only synthetic two-node tests. The following
  `up_proj`→Mul boundary is also executable: the activated gate stays as a
  second device input and is multiplied into the up projection at its sole
  logical output store in the WMMA, exact decode-GEMV, and exact tiled-prefill
  variants. The same two-input ABI adds the residual stream in the sole output
  store of attention `o_proj` and MLP `down_proj` for canonical pre-norm
  blocks; Gemma 2/3 post-normalization remains separate because its Norm is a
  real intervening dependency. Unbiased Llama, Mistral, and Gemma-family
  attention now also dispatches adjacent Q/K/V projections as one exact BF16
  multi-output launch. The kernel treats the three widths as one logical
  output axis while retaining separate allocations, has decode-GEMV and
  tiled-prefill variants, and removes two launches per layer (64 per token for
  a 32-layer model). The same exact multi-output ABI now carries three learned
  column-bias resources: the fusion planner coalesces Qwen's three adjacent
  MatMul→Bias groups into one six-node launch, preserving all bias values while
  removing two launches per layer relative to the already-fused bias baseline.
  Device attention now owns K/V-cache persistence in the attention kernel
  itself. Each Q-head block reads current K/V rows directly while exactly one
  block per KV head writes those rows for future invocations, so no grid-wide
  barrier is needed. This removes the two standalone K/V copies per layer for
  single-request decode/prefill (56 launches across Qwen2.5-7B's 28 layers)
  and the one packed append per layer for batched decode or ragged prefill.
  Standard split-half RoPE is now also folded across the next boundary:
  Q rotates while entering the attention tile, current K rotates once for
  scoring plus cache persistence, and historical cache rows remain rotated.
  This removes another two launches per layer for single-request
  Llama/Mistral/Qwen graphs (56 across Qwen2.5-7B). Matching Gemma 3 uniform
  factors and Llama 3 static per-pair factors now follow the same boundary;
  dynamic LongRoPE and multi-request position schedules deliberately retain
  the standalone path.
  A separately gated decode megakernel now crosses the complete remaining
  attention boundary: one block owns a KV head and all Q heads that share it,
  reuses the input tile across exact BF16 Q/K/V projections, rotates Q/K,
  persists K/V, and computes attention without allocating projection outputs.
  Architecture-tiered output microtiles make weight reads contiguous along K:
  Ada uses four rows per projection warp to halve projection rounds while its
  occupancy remains shared-memory limited, whereas Hopper retains two rows to
  preserve its lower register tier. K/V rows are still projected exactly once
  per owning GQA block. Pair-aligned decoder widths use one packed BF16 weight
  load for each two adjacent K values while keeping activations and
  accumulation in F32; odd widths retain the scalar load loop.
  RoPE frequencies and sine/cosine pairs are likewise invariant across the Q
  heads in a KV-owned block: one half-head on `q_local == 0` now computes each
  pair once, stages it in shared memory, and lets both halves of
  every Q/K row reuse it. This removes `2 * q_per_kv` repeated transcendental
  evaluations per unique pair (14 redundant evaluations for Qwen 2's 7:1 GQA).
  Each pair producer also writes both rotated halves back into the projected
  Q/K buffers in place, removing `(q_per_kv + 1) * head_dim * 4` bytes of
  duplicate shared state per block without another synchronization phase.
  Warp-aligned production heads
  also reduce every Q/K score cooperatively instead of serializing the full
  head-dimension dot product on one thread; unusual head geometries retain the
  scalar reducer. One lane per Q head owns the online-softmax max, denominator,
  and exponential evaluations, then broadcasts its alpha/probability pair to
  the independent value-accumulation lanes instead of repeating identical SFU
  work across the head dimension. The cache loop now stages all 16 independent
  score reductions, advances the same token-ordered softmax recurrence once,
  and lets every value lane consume the coefficient tile afterward. This
  replaces 65 block barriers for a full cache tile (one load plus four per
  token) with four phase barriers while retaining bit-identical recurrence
  order. A sequential K/V shared-tile prototype reduced shared bytes further
  but added a fifth barrier and raised key register tiers (including Gemma 3
  `sm_90` from 32 to 40), reducing theoretical residency; it was rejected.
  It replaces the two established QKV and RoPE-attention launches with one and
  removes their intermediate Q/K/V traffic. `SMID_FUSED_DECODE_MEGAKERNEL=1`
  remains experimental because one block per KV head reduces available
  parallelism; paired H100/L4 measurements, not launch count, decide promotion.
  Multi-row prefill, dynamic LongRoPE, explicit positions, oversized head
  groups, and multi-request batches retain the established kernels.
  Across 28 Qwen2.5-7B layers, the four pointwise
  epilogues remove 112 launches and 10,092,544 bytes (9.63 MiB) of intermediate
  write/read traffic per generated token when fusion is validated and enabled.
  The opt-in
  activation-BF16 lane retains `smid_kernel_<id>_tc` WMMA. The AOT-compiled
  cubin embedded in the `.smid` is naive-f32 and **never loaded**.
- The weighted runtime JIT now queries the active CUDA device and compiles for
  its native compute capability (`sm_80` on A100, `sm_89` on L40S, `sm_90` on
  H100/H200). `SMID_ARCH` remains an explicit, fail-closed lower-architecture
  override; it cannot target newer hardware than the active device. BF16
  promotion rejects pre-Ampere targets before code generation.

**Implication.** The conservative exact-quality L4 lane now bets on coalesced
BF16-weight GEMV for decode plus the existing device-resident attention and
elementwise kernels; activation-WMMA remains outside that lane after its first
Qwen trace failed quality. H100/H200 receive native Hopper-targeted PTX instead
of forward-compatible Ampere PTX. The 1.5–2× claim remains a genuine open
measurement, answerable **only by running L4** — it cannot be settled by adding
tile-DB entries (still a no-op) or merely scaffolding cuBLASLt.

---

## 5. The cost ledger — where the money went

Every paid GPU run to date, from `progress/runs/`:

| Layer | Runs | Success | Spend | What it proves |
|---|---|---|---|---|
| L0 smoke | 1 | 1 | $0.02 | connect, compile, one forward |
| L1 per-kernel | 10 | 7 | $0.26 | each kernel matches CPU reference |
| L2 fingerprint | 2 | 1 | $0.01 | node-by-node logits match |
| L3 serve+probe | 3 | 3 | $0.18 | full deploy loop, `/v1/chat/completions` |
| **L4 benchmark** | **11** | **0** | **$13.63** | *(nothing yet — see below)* |
| **Total** | **27** | **12** | **$14.10** | |

**96% of all GPU spend has gone into L4, which has a 0% success rate.** That is
not waste — it's the cost of shaking out a benchmark harness that had never run
on real silicon, and *every* L4 dollar bought a captured, root-caused failure
(see [failure-catalog.md](failure-catalog.md)). But it is the clearest possible
statement of where the project's risk concentrates: the entire measured-value
proposition sits behind a gate that has cost $13.63 and produced no number yet.

The L4 failure arc (11 runs, each one bug, each fixed offline):
onstart-stub → presigned-curl stall → flashinfer-not-on-PyPI → health-timeout
120→600s → vLLM 0.6.3 rope_scaling → vLLM 0.6.6 transformers-v5 attr →
container-restart/SIGTERM-ignored. The **next** run (#7, hardened, operator-
approved) is the first that could plausibly produce the Phase-1 headline number —
and the `transformers<5.0` fix it depends on is *still unvalidated live*.

---

## 6. Where research mapping is clear vs. murky

**Clear and proven (bankable):**
- The compiler plumbing end-to-end: ingest → IR → codegen → JIT → runtime.
- Exact-equivalent correctness through L3 on real GPUs (357 workspace tests).
- The autonomous dev-loop itself: orchestrator, L0–L3 verifiers, capture,
  replay, the money-safety invariants hard-won in the failure catalog.

**Built but unproven (the honest "asterisk" list):**
- Phase-1 *performance* (1.5–2× at exact quality) — pending the first clean L4.
- Every approximate algorithm — registered, mostly `can_apply: false`.
- CPU target (Phase 3 "5× llama.cpp") — codegen done, no silicon burn-in.

**Scaffold / not started:**
- Calibration + sensitivity analysis (synthetic / empty) — the moat's inputs.
- LoRA + production tenancy (Phase 4) — mostly `todo!()`.
- TRT-LLM comparison — deferred everywhere in practice.

**The murky middle worth a decision:** the project has invested heavily in the
*infrastructure* to measure the thesis (orchestrator, harness, dev-loop) and in
the *exact* lane — both real. It has invested in *scaffolding* the moat (Phase 2
catalog, honesty framework) ahead of being able to validate it. The open
strategic question the docs keep surfacing: **push L4 to its first number
(closing the keystone), or build out gpuemu / local emulation to make L1
iteration $0** before spending more on the L4 shake-out. That decision is
deferred and operator-owned (see CLAUDE.md "Open decision").

---

## 7. Reusable content map

Almost none of the hard-won material here is smid-specific. Where it travels:

| Source material | Reusable as |
|---|---|
| §4 throughput-path findings | "Your perf code might not be wired into anything" — verifying call sites before optimizing |
| §5 cost ledger + L4 arc | "What it actually costs to shake out a GPU benchmark" — a candid spend post-mortem |
| The honesty framework (§2) | "Letting an inference compiler use approximate algorithms *safely*" — error-budget gating as a design pattern |
| [failure-catalog.md](failure-catalog.md) clusters | five standalone posts: money-safety on spot GPUs, debugging un-SSH-able boxes, pinning an LLM-serving stack, designing around platform `no`s, harness footguns |
| The candor itself | "Keeping the gap between the pitch and the proof legible" — this very doc as a template |

---

## See also

- [failure-catalog.md](failure-catalog.md) — every failure behind §5, as
  standalone case studies.
- [../00-vision.md](../00-vision.md) / [../05-algorithm-library.md](../05-algorithm-library.md)
  — the thesis and the moat catalog this maps against.
- [../roadmap/phase-1-exact-spec.md](../roadmap/phase-1-exact-spec.md) — the
  keystone phase; the L4 exit-bar in detail.
- [../roadmap/phase-2-approximation.md](../roadmap/phase-2-approximation.md) —
  the moat lane and its honest self-diagnosis.
- [autonomous-loop.md](autonomous-loop.md) / [dev-loop-automation.md](dev-loop-automation.md)
  — the loop and operating model that produced this evidence.
