# Test Plan

This document defines how Smid is tested at every level: unit, integration, system, benchmark, and quality. It is the contract between implementation and verification. Every lane owns specific tests; every PR must pass its lane's tests plus the cross-lane integration smoke.

## Principles

1. **Test the contract, not the implementation.** The IR contract, the `Algorithm` trait, and the `BlobStore` trait are tested via invariant assertions that outlive any implementation.
2. **Fail fast locally.** The `cargo nextest run --workspace` smoke must catch >95% of regressions before any remote CI spend.
3. **Remote tests are for verification, not discovery.** GPU tests on vast.ai confirm that local-emitted kernels actually run; they are not where we debug compilation errors.
4. **Every algorithm lies until proven otherwise.** Error-model honesty tests are mandatory before an algorithm is registered. See `Algorithm Honesty Tests` below.
5. **Tasks are the source of truth.** Every testable deliverable has a task in the tracker. When code changes, the owning task is updated. When a task completes, its tests are green.

---

## Test Levels

### 1. Unit Tests (Local, < 3 min)

Run via `cargo nextest run --workspace` on every PR and pre-commit.

| Crate | What is tested | Target time |
|---|---|---|
| `smid-ir` | IR construction, SSA validation, serialization round-trip (rkyv), schema version rejection, shape/type consistency | < 10 s |
| `smid-ingest` | Checkpoint parsing (safetensors, GGUF), weight hashing (blake3), CAS dedup, architecture resolution, config validation | < 30 s |
| `smid-cache` | `BlobStore` trait implementations (sled + redb), CAS semantics, `InFlight` dedup, R2 URL resolution | < 10 s |
| `smid-algorithms` | `Algorithm` trait dispatch, applicability filtering, cost model ranking, error model conservatism (random perturbation) | < 20 s |
| `smid-analysis` | Weight-structure decomposition (low-rank, sparse, codebook), sensitivity gradient computation on toy matrices, bundle serialization | < 30 s |
| `smid-selection` | Greedy selection on small graphs, backtracking logic, budget allocation sanity, global validation stub | < 15 s |
| `smid-codegen-cuda` | `.cu` emission sanity (parsable by nvcc), CUTLASS template parameter validation, cubin load via `cudarc` mock | < 15 s |
| `smid-codegen-cpu` | Cranelift module emission, clang intrinsic emission (parsable), AVX-512/AMX/SVE2 feature-gate logic | < 15 s |
| `smid-runtime` | OpenAI API request/response parsing, KV cache page allocator, continuous batching scheduler (mock time), fingerprint validation logic | < 20 s |
| `smid-dispatcher` | `Provider` trait mock, job lifecycle state machine, offer selection logic, cost telemetry rollup | < 10 s |
| `vastai-client` | Mocked vast.ai API calls, error handling, retry logic | < 10 s |

**Unit test invariant:** No unit test requires a GPU, a network call, or a checkpoint > 1 MB. All heavy dependencies are mocked or stubbed.

### 2. Integration Tests (Local or CI Docker, 3–10 min)

Run on PRs that touch cross-crate contracts or on the builder Docker image before remote dispatch.

| Flow | What is tested | Trigger |
|---|---|---|
| **Ingest → IR round-trip** | `smid ingest` on Llama-3-8B safetensors → `module.smid-ir` → reload → compare graphs | Any PR touching `smid-ingest` or `smid-ir` |
| **IR → Analysis → Selection → Compile (CPU)** | Full offline pipeline on a 1–2 layer toy transformer; no GPU needed | Any PR touching `smid-analysis`, `smid-selection`, or `smid-codegen-cpu` |
| **Analysis bundle determinism** | Same checkpoint + calibration → same bundle bytes → same blake3 hash | Any PR touching `smid-analysis` or `smid-cache` |
| **Runtime boot + API smoke** | Start `smid-runtime` with a mock `.smid` binary (no real weights), hit `/healthz`, `/readyz`, `/v1/models`, `/smid/validate-fingerprint` | Any PR touching `smid-runtime` |
| **Dispatcher → Mock Provider** | Enqueue job → mock provision → "run" → webhook → terminate | Any PR touching `smid-dispatcher` |
| **Cross-target compile (smoke)** | Compile a toy graph for `h100-sxm-80gb` and `cpu-x86-64` targets; emit `.cu` and `.o`; do not run | Any PR touching `smid-codegen-*` |

### 3. GPU Smoke Tests (Remote, ~5 min per run)

Dispatched to vast.ai A100 40 GB spot by the CI pipeline on every PR after the local/integration gates pass.

| Test | What is verified | Cost |
|---|---|---|
| **Kernel launch smoke** | The compiled `.smid` binary loads on GPU, runs one forward pass on a synthetic prompt, returns correct token IDs | ~$0.03 |
| **cuBLASLt exact baseline** | Exact-only matmul/attention/softmax path produces bitwise-matching output against a reference CPU path on a 2-layer model | ~$0.03 |
| **Memory smoke** | Binary loads without OOM; KV cache allocates paged memory; max batch size can be formed | ~$0.03 |

**GPU smoke budget:** $50 hard cap per PR. At ~$0.03/test, this allows ~1,500 smoke tests per PR, but in practice we run 3–5 variants per PR.

### 4. Benchmark Tests (Remote, 30 min–2 hr per run)

Run on release candidates, not on routine PRs.

| Benchmark | Hardware | Baselines | Workloads | What is measured |
|---|---|---|---|---|
| **GPU bench v0** | H100 PCIe spot or A100 spot | vLLM 0.7.x, SGLang 0.4.x | `chat-mixed` (smoke), `chat-short` | TTFT, throughput, $/M tokens |
| **GPU bench v1** | H100 SXM, H200 SXM | TRT-LLM 0.16.x, vLLM, SGLang | `chat-mixed`, `long-context-decode`, `long-context-prefill` | TTFT p50/p99, throughput, MMLU-256 |
| **CPU bench v0** | AWS c7i/c8i spot | llama.cpp b3850 | `chat-mixed` | Throughput, CPU util |
| **CPU bench v3** | Granite Rapids, Turin, Graviton 4 | llama.cpp (per SKU) | All default workloads | Throughput, $/M tokens, MMLU |

**Benchmark report:** Markdown + JSON, checked into `bench-results/<release-tag>/`. Regression > 5% on any cell blocks the release.

### 5. Quality Eval Tests (Remote, 12 min–8 hr depending on suite)

| Suite | When | Prompts | What is measured |
|---|---|---|---|
| **MMLU-256** | Every PR (GPU smoke subset) | 256 prompts | Accuracy vs. exact reference; pass if drop < 0.1% for exact-only builds |
| **MMLU-full** | Nightly + release candidates | 15,908 prompts | Accuracy; pass if drop ≤ target (0.5% for Phase 2+) |
| **HellaSwag, GSM8K, HumanEval** | Nightly + release candidates | Full suite | Accuracy; pass if drop ≤ target |
| **Custom eval** | Per-deployment (customer-provided) | Customer prompt set | Agreement rate vs. reference; pass if ≥ 99% |
| **Fingerprint validation** | Runtime on-demand + scheduled | Calibration set embedded in binary | Output hash match; drift alert if divergence > threshold |

### 6. Algorithm Honesty Tests (CI, runs on every `smid-algorithms` PR)

Before any algorithm is registered in the catalog, it must pass:

1. **Random perturbation test:** Inject random noise into weight tiles; measure actual output error; verify it never exceeds the algorithm's declared `error_model` bound.
2. **Calibration conservatism test:** Fit the algorithm on a stock model (Llama-3-8B) calibration set; measure error on held-out tiles; verify the error model is conservative (predicted ≥ actual).
3. **Shape coverage test:** Run the algorithm on all shapes it claims applicability for; verify no panic or miscompile.

**Failure mode:** If an algorithm fails honesty, it is not registered. The PR is blocked until the error model is fixed or the algorithm is removed.

---

## Phase 0 Test Matrix

Phase 0 is 12 weeks. Tests evolve from stubs to real integrations.

| Week | Lane A | Lane B | Lane C | Lane D | Cross-lane |
|---|---|---|---|---|---|
| 1–2 | IR unit tests (shape, SSA, rkyv) | `Algorithm` trait unit tests (mock impls) | Codegen emission unit tests (mock target) | Runtime request parsing tests | — |
| 3–4 | Ingestion → IR integration test (Llama-3-8B) | Exact-only algorithm stubs pass trait tests | `.cu` emission parses with `nvcc --dry-run` | Dispatcher mock provider test | **IR contract freeze review** |
| 5–6 | CAS determinism test | Cost model ranking test on real shapes | CUTLASS template instantiation test | `onstart.sh` end-to-end on A100 spot | — |
| 7–8 | IR schema version rejection test | Error model conservatism test (toy matrices) | Megakernel-of-one compile + load test | Runtime boot + `/healthz` on A100 | **First pipeline integration:** ingest → analyze-stub → select-stub → compile → runtime boot |
| 9–10 | Cross-checkpoint dedup test | Algorithm registration + inventory test | Kernel launch smoke (synthetic prompt) | Benchmark harness v0 report generation | **GPU smoke:** exact path produces tokens |
| 11 | Bundle format stability test | — | Megakernel-of-one correctness test | `$/successful-test` dashboard live | **Full pipeline:** Llama-3-8B → binary → tokens |
| 12 | — | — | — | Phase 0 demo benchmark run | **Exit criteria audit:** ±10% vs vLLM/SGLang |

---

## CI/CD Test Stages

```
PR push
  ├── Stage 1: cargo nextest --workspace (local/GHA, ~3 min)
  │      └── Fail → block PR, no CI spend
  ├── Stage 2: Docker builder image compile (~5 min)
  │      └── Fail → block PR
  ├── Stage 3: Integration tests in builder image (~5 min)
  │      └── Fail → block PR
  ├── Stage 4: GPU smoke dispatch to vast.ai (~5 min wall-clock)
  │      └── Fail → block PR, charge ~$0.10
  └── Stage 5 (release only): Benchmark grid + quality suite
         └── Fail → block release
```

**Stage 4 details:** The dispatcher enqueues a job with `test_set: "smoke"`. The A100 spot box pulls the artifact, runs 3 tests (kernel launch, exact baseline, memory), posts results, shuts down. The GHA check goes green/red.

**Stage 5 details:** Triggered by `git tag v0.x.y-rcN`. The dispatcher fans out across SKUs and baselines. Results are written to R2 and a release-blocking report is generated.

---

## Test Ownership

| Test Category | Owner Lane | Crate(s) | Task Prefix |
|---|---|---|---|
| IR construction / serialization | A | `smid-ir` | `test-ir-*` |
| Ingestion / checkpoint parsing | A | `smid-ingest` | `test-ingest-*` |
| Cache / CAS / sled | A/D | `smid-cache` | `test-cache-*` |
| Algorithm trait / dispatch | B | `smid-algorithms` | `test-algo-*` |
| Weight structure / sensitivity | B | `smid-analysis` | `test-analysis-*` |
| Selection / optimization | B | `smid-selection` | `test-select-*` |
| GPU codegen / kernel emission | C | `smid-codegen-cuda` | `test-gpu-codegen-*` |
| CPU codegen / Cranelift/clang | C | `smid-codegen-cpu` | `test-cpu-codegen-*` |
| Runtime / API / KV cache | D | `smid-runtime` | `test-runtime-*` |
| Dispatcher / CI / Provider | D | `smid-dispatcher` | `test-ci-*` |
| Benchmark harness / baselines | D | `smid-bench` | `test-bench-*` |
| Quality eval / fingerprint | B/D | `smid-eval`, `smid-runtime` | `test-quality-*` |

---

## Exit Criteria Testing

Each phase has measurable exit criteria. The test plan verifies them:

| Phase | Exit Criterion | How It Is Tested |
|---|---|---|
| 0 | `.smid` binary serves OpenAI API requests on H100 | Full pipeline integration test + GPU smoke + benchmark run |
| 0 | Throughput ±10% of vLLM/SGLang | Benchmark harness v0 compares Smid vs. baselines on `chat-mixed` |
| 0 | IR contract stable | Schema freeze test: v0 binary reads v0 archives; v0 binary rejects v1 archives |
| 0 | `Algorithm` trait stable | Trait test coverage > 80%; no breaking changes after week 4 |
| 1 | 1.5–2× over TRT-LLM at exact quality | Benchmark harness v1 on H100/H200; MMLU drop < 0.1% |
| 1 | Mistral + Qwen architectures | Ingestion integration tests for each architecture |
| 2 | 3× over TRT-LLM at <1% MMLU drop | Benchmark harness v2 with quality-aware comparisons |
| 2 | Quality regression detector live | Runtime fingerprint test passes on calibration set |
| 3 | 5× on Granite Rapids, 4× on Turin, 3.5× on Graviton 4 | CPU bench harness v3 per SKU |
| 4 | Tenant deployment live | End-to-end deployment test: ingest → compile → deploy → serve |
| 5 | B200 GA | B200-specific benchmark grid passes |
| 5 | Multi-GPU TP working | 4×H100 tensor-parallel test: same prompt, same output, speedup > 1.8× |

---

## Task Tracking Conventions

Every test deliverable is a task. Tasks follow this lifecycle:

1. **Pending:** Task is defined but not started.
2. **In Progress:** Someone is writing the test or the code it tests.
3. **Blocked:** Waiting on another task (dependency not met).
4. **Completed:** Test is written, runs green in CI, and has been reviewed.

**When a coding agent works on a crate, it must:**
- Check the task list for unblocked tasks in that crate.
- Mark the task `in_progress` before starting.
- Mark the task `completed` when the test passes locally and in CI.
- If a new test is needed (regression found, new feature), create a new task before writing the test.

**Task naming:** `{lane}-{crate}-{description}` — e.g., `A-ir-serialization-round-trip`, `B-algo-error-model-honesty`, `C-gpu-codegen-cutlass-template`.

---

## See Also

- [ci-pipeline.md](ci-pipeline.md) — how tests are dispatched and run.
- [cost-model.md](cost-model.md) — CI cost constraints.
- [local-development.md](local-development.md) — what runs locally vs. remotely.
- [../12-evaluation.md](../12-evaluation.md) — quality eval methodology.
- [../13-benchmarks.md](../13-benchmarks.md) — benchmark harness design.
