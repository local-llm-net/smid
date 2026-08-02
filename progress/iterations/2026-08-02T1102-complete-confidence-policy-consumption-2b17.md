# complete-confidence-policy-consumption
kind: iteration   agent: root   ts: 2026-08-02T11:02:53Z
files: [crates/smid-runtime/src/engine.rs:677,crates/smid-runtime/src/scheduler.rs:685]

## Change

Completed `smid.runtime-policy.v1` consumption across every candidate measured by the confidence batch. The engine now applies accepted per-SKU decisions to exact-prefill K=32, packed BF16 GEMV (standalone and fused projection paths), and indexed greedy prefill in addition to per-family/per-batch decode megakernels. Scheduler prefill selects indexed device ArgMax only when policy enables it; otherwise it transfers terminal logits and computes greedy ArgMax at the established host boundary.

All candidate-specific experiment variables remain higher-priority diagnostic overrides: decode megakernel, K=16/K=32, scalar/packed GEMV, and full-logits/indexed prefill. Without a valid policy or override, every path stays on its baseline.

## Verify

- Full `cargo test --workspace --locked`: pass. CLI 62/62; runtime 114/114; CUDA codegen 88 pass plus 1 diagnostic ignore; component tests 26 pass plus 4 diagnostic ignores; all remaining unit, integration, and doc tests pass.
- `cargo clippy --workspace --all-targets --locked -- -D warnings`: pass.
- `cargo fmt --all -- --check` and `git diff --check`: pass.
- Pure dispatch-policy tests cover absent evidence and true/false override precedence.
- Existing scheduler ragged prefill, mixed sampling, cache rollback, chunking, and first-token tests pass with the fail-closed full-logits baseline.
- Paid GPU spend: $0.00; no instance or volume provisioned.

## Next

Build and pin a portable artifact from this exact pushed source, re-run the read-only H100/L4 preflight, then use the explicit silicon gate to populate and compile the first complete two-SKU runtime policy.
