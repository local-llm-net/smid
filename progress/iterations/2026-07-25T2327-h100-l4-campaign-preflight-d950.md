# h100-l4-campaign-preflight
kind: iteration   agent: codex   ts: 2026-07-25T23:27:00Z
git_sha: d950928
files: [campaigns/l4-bench.yaml,crates/smid-cli/src/main.rs,crates/smid-orchestrate/src/campaign.rs]

## Change

- Pinned the explicitly approved two-job Qwen2.5-7B H100 L4 campaign to
  schema-v7 binary and model content keys built from `b63be5d`.
- Set hard guards of $10 per job and $20 for the session, on-demand capacity,
  a 3600-second wall per job, 80 GB ephemeral disk, and no persistent volume.
- Added a validated `smid_git_sha` campaign field and made it authoritative
  for both orchestrator job identity and the remote `SMID_GIT_SHA` environment.
- Reconciled the manifest with the executable baseline path: this invocation
  measures vLLM 0.6.6 only and makes no SGLang or TensorRT-LLM claim.

## Immutable inputs

- Binary:
  `artifacts/smid-binary/6e/6e215e1139380f65d2985352dacd4fc19b89b9c4a9505aed625a83dab329dd9e`
- Model:
  `artifacts/model-weights/a0/a0526090f4123f3e9c4bd5c6c5ad149db9c7a6cef9b5f89c8bec0057c740d24e`
  (15,241,112,980 bytes)
- Artifact source commit: `b63be5d`

## Verify

- `cargo test -p smid-orchestrate -p smid-cli` — 72 passed
- `cargo clippy -p smid-orchestrate -p smid-cli --all-targets -- -D warnings`
- `cargo fmt --all -- --check`
- `git diff --check`
- Release control plane rebuilt with `cargo build --release -p smid-cli`.
- Dry-run expanded exactly two L4 jobs and no volume.
- Read-only live preflight:
  - bucket `smid-test`: binary present, model present
  - Vast account: 0 active instances, 0 `smid-*` labelled
  - persistent storage: none configured, 0 account volumes
  - two compatible on-demand H100 SXM 80 GB offers
  - cheapest offer `34211765` at $2.9556/hour
  - projected two-job full-wall spend $5.91
  - hard selected-plan ceiling $20.00

No instance was provisioned during build, upload, dry-run, or preflight.

## Next

Invoke this exact approved campaign once with `--confirm-spend`, monitor
heartbeats/logs and teardown, then triage both results before choosing the next
performance checkpoint. Any retry or plan expansion requires fresh approval.
