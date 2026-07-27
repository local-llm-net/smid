# batched-sampled-decode
kind: iteration   agent: codex   ts: 2026-07-27T09:48:46Z
git_sha: 1ca9510
files: [crates/smid-runtime/src/engine.rs, crates/smid-runtime/src/scheduler.rs]

## Change

Keep temperature, top-k, and top-p decode requests in the continuous batch.
The engine now captures one LM-head logits row per request from a shared model
pass with exact row positions and independent KV caches. The scheduler applies
each request's own sampling policy and seeded RNG, while all-greedy batches
retain their token-only device Argmax path.

## Why

Sampled requests previously left the decode batch and replayed the complete
model individually. That preserved API semantics but discarded the principal
continuous-batching benefit: sharing model weight reads across concurrent
requests.

## Verify

- Engine regression returned the exact two logits rows for independently aged
  requests.
- Scheduler regression kept a seeded non-argmax sample beside a greedy peer,
  with the greedy request still selecting its row's argmax.
- Full workspace tests passed, including 81 runtime tests and the pre-existing
  single ignored test.
- Workspace clippy with warnings denied, rustfmt check, and diff check passed.

## Next

Build and upload the release artifact, run the local six-tag component slice,
pin the new digest, and perform the strict read-only L1 preflight without
provisioning paid compute.
