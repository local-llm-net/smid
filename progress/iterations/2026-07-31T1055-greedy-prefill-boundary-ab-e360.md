# greedy-prefill-boundary-ab
kind: iteration   agent: dipankar   ts: 2026-07-31T10:55:05Z
files: [crates/smid-component-tests/src/l1.rs:1640,crates/smid-cli/src/main.rs:2872]

## Outcome

Extended the paid confidence batch to measure the greedy ragged-prefill
boundary rather than validating it only by source inspection.

## Experiment

- Builds one deterministic Gather→BF16 LM-head→ArgMax module on the target GPU.
- Runs a ragged batch with 451 prompt rows and three terminal rows.
- Compares full-logits return against indexed terminal-row ArgMax on the same
  engine and exact inputs.
- Fails the confidence job on any token mismatch.
- Uploads raw timing vectors, median speedup, vocabulary width, selected-row
  count, and explicit device-to-host byte counts in `confidence.json`.

## Validation

- Component-test suite passed.
- CLI and component crates compile.
- Strict Clippy passed for both crates.
- Formatting and diff checks passed.
