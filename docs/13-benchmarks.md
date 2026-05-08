# 13 — Performance Benchmarks

Benchmarking against established stacks is a **first-class, recurring deliverable** — not a one-shot evaluation. Every Smid release reports throughput / latency / quality / `$/M-token` against pinned versions of the relevant production stack on the same hardware.

| Target | Baseline stacks |
|---|---|
| GPU | **TensorRT-LLM**, **vLLM**, **SGLang** |
| CPU | **llama.cpp** (with optional cross-target sanity runs against llama.cpp's CUDA/Metal builds) |

These are not the only inference systems in the world, but they are the ones our customers measure us against.

## The honest-comparison rules

Smid's "Nx faster" claims are gated on cited:

1. **Pinned baseline version.** A specific git SHA or release tag. Not "vLLM main as of last week."
2. **Hardware SKU.** "H100 SXM 80GB" not "H100." "Granite Rapids 6979P with MRDIMM-8800" not "Xeon."
3. **Workload distribution.** Prompt-length distribution, batch size, decode-vs-prefill mix. Provided as a content-hash of the workload spec.
4. **Matched-quality threshold.** Smid's quality target was within X of the baseline (typically MMLU drop ≤ 0.5%, custom-eval agreement ≥ 99%).

Without all four cited, the claim doesn't ship.

## Baseline images

Each baseline ships as a versioned Docker image, built and tagged in our CI:

```
ghcr.io/neul-labs/baselines/vllm:0.7.3-cuda12.6
ghcr.io/neul-labs/baselines/sglang:0.4.2-cuda12.6
ghcr.io/neul-labs/baselines/tensorrt-llm:0.16.0-cuda12.6
ghcr.io/neul-labs/baselines/llama.cpp:b3850
ghcr.io/neul-labs/baselines/llama.cpp-cuda:b3850-cuda12.6
ghcr.io/neul-labs/baselines/llama.cpp-metal:b3850-metal
```

Pinning the image means a Smid binary measured today can be re-compared against today's vLLM tomorrow, and against tomorrow's vLLM tomorrow, all from the same Smid binary. We refresh baseline pins quarterly (Phase 0 onward) and on-demand when an upstream release is meaningful.

We **tune** each baseline for fairness:

- **vLLM** → tensor-parallel = (1 if single-GPU SKU, else NVLink-aware), `--max-num-seqs` set to match Smid's batch ceiling, `--enable-chunked-prefill`, paged-KV ON, FP8 ON if SKU supports.
- **SGLang** → similar settings; structured-output features OFF for like-for-like throughput tests, ON for structured-output-specific tests.
- **TensorRT-LLM** → built with the `--gemm_plugin auto`, FP8 / FP4 enabled where supported, `--paged_kv_cache`, batch size / max input length matched.
- **llama.cpp** → `-t` set to physical cores, `-fa` (flash-attention) ON where supported, `-ub` (continuous batching) ON, `--cache-type-k`/`--cache-type-v` matched to the precision Smid uses. AMX path enabled where supported.

The exact configs live in `benches/configs/<baseline>.yaml`, version-controlled.

## Workload library

A workload spec is a hashable artifact:

```text
Workload {
    name:                String,         // "long-context-decode-32k"
    prompt_distribution: Distribution,   // sampled from a corpus or generated
    prompt_lengths:      LengthDist,     // truncated normal etc.
    response_lengths:    LengthDist,
    batch_sizes:         Vec<u32>,       // sweep
    qps_pattern:         QpsPattern,     // closed-loop / open-loop / burst
    duration_or_count:   StopCondition,
    sampling_params:     SamplingParams, // temperature, top_k, top_p
}
```

We ship a small library of these for Phase 0:

| Workload | Profile | Baseline-stack focus |
|---|---|---|
| `chat-short` | 100 in / 200 out, batch 1–32 | Chat APIs |
| `chat-mixed` | 200–2k in / 100–500 out, batch 8–64 | General chat |
| `long-context-prefill` | 16k–32k in / 100 out, batch 1–4 | RAG / long-context |
| `long-context-decode` | 200 in / 16k out, batch 1–8 | Coding agents |
| `embeddings-batch` | 256 in / 0 out, batch 256–1024 | Embedding services |
| `code-generation` | 500 in / 1k out, batch 1–8 | Coding assistants |
| `structured-output` | 200 in / 500 out with constraints | Tool-call / JSON-mode |

Each is content-hashed. Benchmark results are keyed by `(smid_binary_hash, baseline_image, hardware_id, workload_hash)` and cached.

## Running a benchmark

```
$ smid bench \
    --binary    ./build/llama-3-8b-h100.smid \
    --baselines vllm,sglang,tensorrt-llm \
    --workload  chat-mixed \
    --hardware  h100-sxm-80gb \
    --quality-suite mmlu-256

[1/N] Provisioning H100 SXM via vast.ai (spot)... bid $1.40/hr
[2/N] Pulling baselines: vllm:0.7.3, sglang:0.4.2, trt-llm:0.16.0
[3/N] Pulling Smid binary: ./build/llama-3-8b-h100.smid (3.8 GB)
[4/N] Smoke check: each baseline answers a known-prompt correctly
[5/N] Running workload chat-mixed... 30 min wall-clock
[6/N] Running quality suite mmlu-256 against each... 12 min
[7/N] Generating report...

Wrote ./bench-results/2026-05-08-llama3-8b-h100/
       summary.md     — markdown table
       summary.json   — machine-readable
       traces/        — per-baseline raw trace data
       plots/         — latency p99 distributions etc.
```

## Report format

The markdown summary is the canonical artifact. One row per baseline + Smid:

| Stack | TTFT p50 | TTFT p99 | Throughput | $/M tokens | MMLU-256 |
|---|---|---|---|---|---|
| vLLM 0.7.3 | 142 ms | 318 ms | 8,200 tok/s | $0.31 | 67.4% |
| SGLang 0.4.2 | 138 ms | 290 ms | 9,400 tok/s | $0.27 | 67.4% |
| TRT-LLM 0.16.0 | 110 ms | 260 ms | 11,800 tok/s | $0.21 | 67.4% |
| **Smid v0.3.0** | **94 ms** | **220 ms** | **22,400 tok/s** | **$0.11** | 67.0% |

Plus the four required citations (hardware SKU, workload hash, quality threshold, baseline image tags) appended to the report so claims travel with their context.

## Continuous benchmarking

Every Smid release runs the full benchmark grid (all default workloads × all GPU baselines × all CPU baselines × at least one SKU per backend). Results are checked into `bench-results/<release-tag>/` and compared against the previous release. A regression > 5% on any cell is a release-blocker.

For PRs, we run a smaller "smoke benchmark" — `chat-mixed` workload on a single SKU per backend, single baseline (vLLM for GPU, llama.cpp for CPU). This is the routine signal for Phase 1+.

## Phase-by-phase plan

| Phase | Benchmark deliverable |
|---|---|
| **0** | Pinned Docker images for all four baselines; reproducible workload spec; first comparison run on Llama-3-8B vs vLLM/SGLang on A100 + llama.cpp on AWS `c7i`. Report format established. |
| **1** | TRT-LLM baseline added; H100/H200 sweeps; long-context workloads added; quality-suite integration. |
| **2** | Quality-aware comparisons (Smid at <1% MMLU drop vs. baselines at exact); approx-vs-exact dose-response curves; the "claim 3× faster" report format finalised. |
| **3** | Per-CPU-SKU comparisons against llama.cpp on every CPU backend (AMX / Zen / SVE2). |
| **4** | LoRA benchmarks: vLLM multi-LoRA mode and SGLang's similar mode; Smid pinned-base vs per-LoRA-recompile. |
| **5** | GA: full grid; case studies by SKU. |

## Fairness traps to avoid

- **Comparing tuned-Smid to default-vLLM.** Always tune the baseline; never compare against a stack's default config.
- **Cherry-picking the workload.** All claims must cite the workload hash. We never claim "Smid is 4× faster" without saying which workload.
- **Mixing batch sizes.** Throughput at batch 64 is not throughput at batch 1; we report both.
- **Using stale baseline versions.** Baseline pins refresh quarterly so we're never claiming wins against year-old vLLM.
- **Skipping quality.** Speed without matched quality is meaningless; every benchmark row carries a quality column.

## See also

- [12-evaluation.md](12-evaluation.md) — quality methodology (orthogonal to perf).
- [development/cost-model.md](development/cost-model.md) — `$/successful-test` is for our CI; `$/M tokens` here is for serving.
- [adr/0012-benchmark-harness.md](adr/0012-benchmark-harness.md) — design rationale.
