# 12 — Quality Evaluation

Evaluation answers: **does this Smid binary preserve quality?** It is distinct from [13-benchmarks.md](13-benchmarks.md) (which answers "is it fast?") and from [11-calibration.md](11-calibration.md) (which is the input to compilation, not a measurement).

We measure quality at three points:

1. **Compile-time global validation.** After selection, before packaging. If global quality on the calibration set fails the user's target, we backtrack (see [06-selection.md](06-selection.md)).
2. **Pre-deployment evaluation.** The binary is run through a quality eval suite; a regression vs. the exact-everywhere reference fails the deploy.
3. **Production fingerprint validation.** The runtime exposes `/smid/validate-fingerprint`; a scheduled job runs it and alerts on drift.

## Standard eval suites

Defaults shipped with Smid for Phase 0. Each is a list of prompts + scoring procedure.

| Suite | What it measures | Scope | Phase |
|---|---|---|---|
| **MMLU** | Multitask academic knowledge (57 subjects) | Lead metric for general LLMs | 0 |
| **HellaSwag** | Commonsense inference | General-domain QA | 0 |
| **GSM8K** | Math reasoning (grade-school) | Reasoning | 0 |
| **HumanEval** | Python code generation (pass@1) | Code-domain models | 0 |
| **MBPP** | Python code generation (extended) | Code-domain models | 1 |
| **MT-Bench** | Multi-turn conversation, judged by stronger LLM | Chat-style models | 1 |
| **GPQA Diamond** | Graduate-level STEM, expert-validated | High-quality reasoning | 2 |
| **BBH** | BIG-Bench Hard (23 challenging tasks) | Distribution-tail reasoning | 2 |
| **AGIEval** | Cross-domain (legal, math, sciences) | Distribution coverage | 2 |
| **TruthfulQA** | Resistance to hallucination | Hallucination check | 3 |

We don't *invent* evals. We *bundle* the standard ones and provide a reproducible runner.

## Custom evals

Standard evals are a starting point but **miss the failure modes that matter in production**. A model that scores 81.2% on MMLU and 81.0% on MMLU after Smid compilation could still fail on the customer's specific prompt patterns.

We provide `smid eval custom` which:

- Accepts a JSONL file of `(prompt, reference)` pairs or `(prompt, scoring_function)` pairs.
- Runs both the Smid binary and an exact-reference path (e.g., the original safetensors via `transformers`).
- Reports per-prompt agreement rate, divergence statistics, and any prompt where divergence exceeds a threshold.

For chat / structured-output / agent workloads, the reference is whatever the customer is using as ground truth in their existing eval pipeline. This is the eval that *actually matters* for production sign-off.

## Quality fingerprint

Embedded in every `.smid` binary:

```text
QualityFingerprint {
    calibration_set_hash: [u8; 32],
    eval_suite_version:   u32,
    expected_outputs:     Vec<ExpectedOutput>,    // hashes; not full text
    threshold:            f32,                    // max divergence ratio
}
```

`POST /smid/validate-fingerprint` re-runs the calibration set through the binary, hashes the outputs, and compares to `expected_outputs`. Returns `pass` / `fail` with divergence stats.

This is *mandatory in production*. Drift between a binary's compile-time quality and its runtime quality (caused by hardware changes, driver updates, numerical noise) is a real failure mode and we want it discoverable.

## Regression detection

Production deployments run `validate-fingerprint` on a schedule (recommended: nightly). If the fingerprint fails:

- **Hardware drift suspected.** Run on a known-good replacement instance; if it passes, the original instance is the issue (driver / firmware / hardware).
- **Software drift suspected.** Compare against a known-good binary on the same hardware; if both fail, an environmental change occurred.
- **Real quality regression.** If neither hypothesis fits, the binary itself is bad — likely a calibration / selection bug. Rollback.

We surface all three causes in the alert payload so operators can route correctly.

## What we *don't* do

- **Eval *every* commit on the full suite.** Full MMLU is ~8 GPU-hours. We run a fast subset on every PR (`smid-default-quick` calibration + 256-prompt MMLU subset) and the full suite on release candidates only.
- **Use perplexity as the lead metric.** Perplexity is a terrible proxy for production quality. We use task accuracy + custom-eval agreement.
- **Compare against the original FP32 model.** The reference is whichever version of the model the customer is using in production today (typically FP16 or BF16). Smid vs. exact-FP32 comparisons are misleading.

## Reproducibility

- Standard eval suites are pinned to specific commits / versions in the suite registry. `smid eval mmlu --version v1` gets the same results today and in 2027.
- Custom evals are content-addressed by the prompt set + scoring function hash.
- Eval results are content-addressed by `(binary_hash, eval_suite_hash, hardware_id)` and cached. Re-running the same eval against the same binary on the same hardware is a cache hit.

## What "passing" means

The contract for sign-off:

1. Compile-time global validation passes (the binary's calibration check returned `pass`).
2. Pre-deploy eval suite shows ≤ user-specified MMLU drop (default 0.5%).
3. Custom eval (if provided) shows ≥ user-specified agreement (default 99% on per-prompt comparison).
4. Production fingerprint validation passes on the target hardware on day 0.

Failing any of these blocks the deploy. We surface which one failed clearly.

## See also

- [06-selection.md](06-selection.md) — global quality validation as part of selection's backtracking loop.
- [11-calibration.md](11-calibration.md) — calibration sets, distinct from eval suites.
- [13-benchmarks.md](13-benchmarks.md) — performance benchmarks; orthogonal to quality.
