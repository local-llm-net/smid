# ADR 0012 — Benchmark harness with pinned Docker baselines

- Status: Accepted
- Date: planning phase

## Context

Smid's value prop is "3–5× cost-per-token reduction vs. production stacks." We need a benchmark harness that backs that claim continuously, not just at evaluation milestones, and that satisfies the four required citations on every "Smid is Nx faster" claim:

1. Pinned baseline version.
2. Hardware SKU.
3. Workload distribution.
4. Matched-quality threshold.

## Decision

**Benchmark harness with pinned versioned Docker baselines, run as a recurring deliverable in every phase.**

Baselines:

- **GPU**: TensorRT-LLM, vLLM, **SGLang**.
- **CPU**: llama.cpp (with optional cross-target llama.cpp CUDA / Metal builds for sanity).

Each baseline ships as a versioned Docker image. The harness orchestrates a comparison run on the same hardware against the same workload spec.

## Consequences

### Positive

- **Reproducibility.** Pinned image tags mean today's bench result is comparable to next month's.
- **Continuous.** The harness runs on every Smid release plus a smoke version on every PR. Regressions don't hide.
- **Honest claims.** The four-citation rule is enforced at the report level; reports without all four cited don't ship.
- **Fairness.** Each baseline is *tuned*, not run with defaults. We document and version-control the tunings.

### Negative

- **Cost.** Running every baseline on every release is non-trivial GPU-hours. Mitigation: bench grid is curated (not exhaustive); per-PR smoke is one baseline; full grid only on releases.
- **Maintenance.** Pin updates quarterly mean curating each baseline's config when they release. Mitigation: small expected delta per quarter; team pattern.
- **Baseline tuning is its own skill.** vLLM and SGLang have many knobs; tuning is real work. Mitigation: invest once per baseline, document the choices.

## Baseline images (illustrative pins)

```
ghcr.io/neul-labs/baselines/vllm:0.7.3-cuda12.6
ghcr.io/neul-labs/baselines/sglang:0.4.2-cuda12.6
ghcr.io/neul-labs/baselines/tensorrt-llm:0.16.0-cuda12.6
ghcr.io/neul-labs/baselines/llama.cpp:b3850
ghcr.io/neul-labs/baselines/llama.cpp-cuda:b3850-cuda12.6
ghcr.io/neul-labs/baselines/llama.cpp-metal:b3850-metal
```

We refresh quarterly. When upstream ships something meaningful (new attention kernel, new batching strategy), we pin the new release and re-run the grid; old releases remain available for historical comparison.

## Tuning conventions

| Baseline | Tunings |
|---|---|
| vLLM | tensor-parallel = NVLink-aware; `--max-num-seqs` matches Smid's batch ceiling; `--enable-chunked-prefill`; paged-KV ON; FP8 ON if SKU supports |
| SGLang | similar settings; structured-output features OFF for like-for-like, ON for structured-output-specific tests |
| TensorRT-LLM | `--gemm_plugin auto`, FP8 / FP4 enabled where supported, `--paged_kv_cache`, batch / max-input matched |
| llama.cpp | `-t` set to physical cores, `-fa` ON where supported, `-ub` ON, `--cache-type-k` / `-v` matched to Smid's precision; AMX path enabled where supported |

The exact YAML configs live in `benches/configs/<baseline>.yaml`, version-controlled.

## Workload library

A workload spec is a hashable artifact:

```rust
struct Workload {
    name:                String,
    prompt_distribution: Distribution,
    prompt_lengths:      LengthDist,
    response_lengths:    LengthDist,
    batch_sizes:         Vec<u32>,
    qps_pattern:         QpsPattern,
    duration_or_count:   StopCondition,
    sampling_params:     SamplingParams,
}
```

Default workload library (Phase 0):

- `chat-short` (100 in / 200 out, batch 1–32) — chat APIs.
- `chat-mixed` (200–2k in / 100–500 out, batch 8–64) — general chat.
- `long-context-prefill` (16k–32k in / 100 out, batch 1–4) — RAG / long-context.
- `long-context-decode` (200 in / 16k out, batch 1–8) — coding agents.
- `embeddings-batch` (256 in / 0 out, batch 256–1024) — embedding services.
- `code-generation` (500 in / 1k out, batch 1–8) — coding assistants.
- `structured-output` (200 in / 500 out with constraints) — tool-call / JSON-mode.

Each is content-hashed. Benchmark results are keyed by `(smid_binary_hash, baseline_image, hardware_id, workload_hash)` and cached.

## Report format

The markdown summary is the canonical artifact. Plus a JSON file for tooling. Plus per-run trace blobs for forensics. See [../13-benchmarks.md](../13-benchmarks.md) for the example layout.

## The four-citation rule

Any "Smid is Nx faster" claim must travel with:

1. **Pinned baseline version** (image tag).
2. **Hardware SKU** (e.g., "H100 SXM 80GB").
3. **Workload distribution** (workload spec hash).
4. **Matched-quality threshold** (e.g., "MMLU drop ≤ 0.5%, custom-eval agreement ≥ 99%").

Reports without all four are not allowed to ship. The harness emits the report with all four populated; we never strip them.

## Phase deliverables

- Phase 0: harness v0; pinned images built/tagged in CI; reproducible workload spec; first comparison run.
- Phase 1: TRT-LLM baseline added; H100/H200 sweeps; long-context workloads; quality-suite integration.
- Phase 2: quality-aware comparisons; dose–response curves; final "claim Nx faster" format.
- Phase 3: per-CPU-SKU comparisons against llama.cpp on every CPU backend.
- Phase 4: LoRA benchmarks (vLLM multi-LoRA, SGLang's similar mode).
- Phase 5: full grid; case studies by SKU.

## Alternatives considered

### Run upstream baselines from PyPI / GitHub mainline

Not reproducible. mainline can break tomorrow. Pinned images are the minimum bar.

### Outsource benchmarks to a third-party (e.g., MLCommons)

MLPerf is too coarse; our targets and workloads are specific. We need our own harness for our claims.

### Compare against in-house references only

Self-serving. Public credibility comes from comparison against the stacks customers know.

## See also

- [../13-benchmarks.md](../13-benchmarks.md).
- [../12-evaluation.md](../12-evaluation.md).
- [../development/ci-pipeline.md](../development/ci-pipeline.md).
