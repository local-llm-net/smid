# 11 — Calibration

The calibration set is the load-bearing input to the analysis stage. It tells us how the model behaves under realistic prompts, which determines per-tile sensitivity, which determines per-tile error budgets, which determines selection. **Garbage in, garbage out:** a bad calibration set produces a Smid binary that looks fine on benchmarks and fails on production traffic.

This document is the contract for what a calibration set is, how to build one, and how to avoid the common failure modes.

## What a calibration set is

A calibration set is a list of prompts, optionally paired with reference completions, structured as:

```text
CalibrationSet {
    schema_version: u32,
    name:           String,                    // e.g. "llama-3-mixed-2026-05"
    description:    String,
    prompts:        Vec<CalibrationItem>,
    metadata:       CalibrationMetadata,       // distribution stats, sample size, source notes
}

CalibrationItem {
    prompt:         String,
    reference:      Option<String>,            // for quality measurement
    weight:         f32,                       // importance weight in the corpus
    domain_tag:     Option<String>,            // "code", "math", "general", ...
}
```

It is rkyv-archived, content-hashed, and cached alongside analysis bundles.

## Default calibration sets we ship

Curated mixes for Phase 0, in increasing breadth:

| Name | Prompts | Composition | When to use |
|---|---|---|---|
| `smid-default-quick` | 256 | 50% MMLU, 25% HellaSwag, 15% GSM8K, 10% HumanEval | Smoke tests, dev iteration |
| `smid-default` | 4,096 | 25% MMLU, 20% HellaSwag, 15% GSM8K, 15% HumanEval, 15% MT-Bench, 10% chat | Reasonable production starting point |
| `smid-default-large` | 32,768 | Same composition × 8 sample size | Higher confidence in sensitivity tail |
| `smid-code` | 4,096 | 80% HumanEval, MBPP, custom code prompts | Code-generation deployments |
| `smid-multilingual` | 4,096 | 14-language XNLI / Belebele / FLORES sample | Multilingual deployments |

These are starting points. We ship them with the compiler so a user can run `smid analyze --calibration smid-default ...` without provisioning anything else. **They are not a substitute for domain-specific calibration in production.**

## The hard rule: production calibration

**A default calibration set must not become "what everyone uses in production."** That's how we end up with binaries that pass MMLU and fail chatbot traffic.

For any production deployment we recommend:

1. **Sample 1,000–10,000 real prompts** from production traffic over a representative time window (typically 7–30 days, capturing variance across days/users/topics).
2. **Strip PII** with the production-traffic sampling tool (see below).
3. **Tag by domain** if your traffic has clear segments (chat / search / code / structured-output).
4. **Build the calibration set** with `smid calibration build` from the sampled corpus.
5. **Refresh quarterly**, or on any major prompt-distribution shift.

The compile artifact is content-addressed by calibration set hash, so a refreshed calibration set produces a new binary; you redeploy when the new binary passes your CI gates.

## The production-traffic sampling tool

`smid calibration sample` is a Rust CLI that:

- Pulls request/response logs from a configurable source (S3, GCS, OpenSearch, Postgres — adapter pattern).
- Runs the prompts through a PII filter (presidio-style: emails, phone numbers, names; configurable).
- Stratifies by domain tag (heuristic or user-provided regex).
- Samples down to a user-specified target size with importance reweighting.
- Emits a calibration set ready for `smid analyze`.

This tool is part of the v1.0 deliverable (Phase 5 Lane D). Pre-v1.0, customers run their own sampling and provide a JSONL file.

## Calibration quality metrics

A good calibration set has:

| Property | What it means | Why it matters |
|---|---|---|
| **Coverage** | Every prompt-template / domain / format used in production appears | Otherwise sensitivity is biased toward what *was* sampled |
| **Length distribution match** | Same prompt-length and reference-length distribution as production | Long-context behaviour is sensitive to attention-stage selections |
| **Quality variance** | Mix of easy and hard prompts, not just easy ones | Hard prompts surface low-sensitivity tiles that aggressive approximation can break |
| **Recency** | Generated within the last quarter | Prompt distributions shift; old calibration is increasingly wrong |
| **Volume** | ≥ 4,096 items for production analysis | Below this, gradient sensitivity has too much noise |

We compute these as part of `smid calibration validate` and gate analysis on a passing score.

## Per-LoRA calibration

For per-LoRA recompile mode, the calibration set is **specific to the LoRA's domain**. A customer-specific calibration set lives alongside the LoRA in the customer's deployment pipeline. The calibration hash being part of the cache key means the same Smid version + same LoRA + same calibration produces deterministic binaries.

For the (research) LoRA-aware specialization mode (see [10-lora.md](10-lora.md)), the calibration set must include LoRA-perturbed forward passes — the sensitivity benchmark explicitly tests this.

## Quality fingerprint

Every Smid binary embeds the calibration set used at compile time + a hash of the expected outputs. The runtime can re-validate (`POST /smid/validate-fingerprint`) on demand. Drift between the compile-time and runtime fingerprint is a signal of:

- Hardware changes (GPU swapped under us)
- Driver / numerical changes (CUDA upgrade)
- Production prompt distribution shift (a different signal — the binary hasn't drifted, the world has)

We surface all three with separate metrics so users can tell which is happening.

## The "what could go wrong" list

- **Cherry-picking calibration prompts.** A motivated team picks easy prompts; the sensitivity scores are too forgiving; aggressive approximations get selected; production fails. Mitigation: require a minimum length-distribution match against a held-out validation set; reject calibration sets that fail.
- **Calibration drift.** A calibration set built today reflects last quarter's prompts. Prompt distributions shift fast in production. Mitigation: quarterly refresh as default; runtime fingerprint validation as monitoring.
- **Synthetic / scraped calibration that's actually OOD.** "I scraped some prompts from Reddit" → bad calibration if your product is enterprise legal docs. Mitigation: production-traffic sampling tool is the recommended path.
- **Calibration set leaks PII.** A test artifact gets uploaded; PII is in it. Mitigation: PII filter is mandatory in the sampling tool; calibration sets carry a `pii_filter_version` field; refusing-to-load entries with no filter version is dev-side.
- **Insufficient volume for sensitivity tail.** 256 prompts gives noisy gradient sensitivity for a 70B model. Mitigation: warn below 4,096; gate analysis below 1,024.

## See also

- [04-analysis.md](04-analysis.md) — how analysis consumes calibration sets.
- [12-evaluation.md](12-evaluation.md) — quality eval methodology, distinct from calibration but related.
- [13-benchmarks.md](13-benchmarks.md) — performance benchmarking is a separate concern from calibration.
