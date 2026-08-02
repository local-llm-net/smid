# per-cell-runtime-policy
kind: iteration   agent: root   ts: 2026-08-02T10:52:10Z
files: [crates/smid-runtime/src/policy.rs:1,crates/smid-runtime/src/engine.rs:619,crates/smid-cli/src/main.rs:1779]

## Change

Added a versioned `smid.runtime-policy.v1` artifact and connected confidence telemetry to runtime dispatch. `smid telemetry confidence --policy-output <path>` now selects the newest immutable result per GPU SKU and retains an independently gated decision, paired median speedup, relative MAD, and reason for all six decode model-family topologies at live batch sizes 1/2/4/8. It also carries exact-prefill, packed-GEMV, and indexed-prefill evidence for subsequent dispatch extensions.

The CUDA engine loads `SMID_RUNTIME_POLICY` once at compilation, validates its schema and active `SMID_GPU_SKU`, classifies each full-decode fusion group as standard Llama/Mistral, Qwen 2, scaled Llama 3, Qwen 3, Gemma 2, or Gemma 3, and precomputes enabled batch tiers by fusion head. Only explicit `enable` cells dispatch the megakernel. Missing/unknown/rejected/noisy cells retain the split baseline. `SMID_FUSED_DECODE_MEGAKERNEL=0|1` remains a deterministic diagnostic override for paired experiments.

## Why

The confidence campaign already measures 24 independent decode cells per GPU, but production dispatch still used one process-wide boolean. That all-or-nothing gate could discard valid wins for one family or batch tier because another topology regressed. The policy artifact turns the batched learnings into constant-time, evidence-derived runtime choices without weakening correctness or stability gates.

## Verify

- Full `cargo test --workspace --locked`: pass. CLI 62/62; runtime 114/114; CUDA codegen 88 pass plus 1 diagnostic ignore; component tests 26 pass plus 4 diagnostic ignores; all remaining unit, integration, and doc tests pass.
- `cargo clippy --workspace --all-targets --locked -- -D warnings`: pass.
- `cargo fmt --all -- --check` and `git diff --check`: pass.
- Policy serialization/validation tests reject unknown schema and non-finite metrics.
- Six-family classifier test pins the runtime labels to the confidence-matrix labels.
- Dispatch test proves only recorded batch tiers enable and explicit overrides take precedence.
- Telemetry test proves one slow Gemma 2 batch-4 cell stays baseline, one failed Qwen 2 batch-8 cell rejects, and an unrelated Llama batch-1 cell remains enabled in the same policy.
- Read-only live-bucket invocation found no valid confidence document and refused to write a policy, confirming absent evidence fails closed.
- Paid GPU spend: $0.00; no instance or volume provisioned.

## Next

Refresh the portable artifact and H100/L4 campaign pin from this pushed source. After silicon evidence lands, compile the two-SKU runtime policy and extend the same artifact consumption to exact-prefill K=32, packed BF16 GEMV, and indexed greedy-prefill dispatch.
