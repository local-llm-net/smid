# Strategy and tooling reset

kind: iteration   agent: codex   ts: 2026-08-26T10:40:00Z
git_sha: working-tree
files: [README.md,docs/STRATEGY.md,docs/NOW.md,xtask/src/main.rs]

## Change

Narrowed the launch target to exact Qwen2.5-7B batch-8 serving on L4, retained
the 1.7x tuned-vLLM gate, made the bundle plus native/vLLM adapters the modular
product boundary, replaced duplicate documentation, and added one `cargo
xtask` surface for local development, HF inputs, Hetzner storage, Vast safety,
cache management, and the north-star launch.

## Why

The broad platform story and many overlapping operator scripts made the next
decision unclear. The retained evidence shows Smid at 0.356x vLLM in its best
exact batch-8 row, so the work must be driven by end-to-end attribution rather
than additional unranked kernel ideas.

## Verify

Repository metadata resolves with the new workspace member; formatting,
targeted compilation, help smoke tests, documentation links, and stale-secret
contract scans are part of this change's verification pass.

## Next

Run the canonical exact-L4 preflight, retain a post-tier-fix paired row, and
capture an Nsight attribution artifact assigning at least 90% of Smid time
before selecting the next performance hypothesis.
