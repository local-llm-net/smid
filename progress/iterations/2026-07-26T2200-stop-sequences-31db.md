# stop-sequences
kind: iteration   agent: codex   ts: 2026-07-26T22:00:13Z
files: [crates/smid-runtime/src/api.rs, crates/smid-runtime/src/scheduler.rs, crates/smid-runtime/src/server.rs]

## Change

Implemented OpenAI-compatible `stop` as either one string or an array of up to
four non-empty strings. The server tokenizes request stops with the bundled
model tokenizer and merges them with the model EOS sequence.

The scheduler now supports multi-token terminal sequences. It withholds only
the longest possible incomplete stop prefix, flushes tokens as soon as they are
safe, removes a completed stop from blocking output, and never sends matched
stop tokens over SSE.

## Why

Model EOS alone does not implement the OpenAI chat contract. Naively emitting
each token immediately makes arbitrary multi-token stops impossible for
streaming because the server cannot retract already delivered text. Bounded
prefix buffering provides correct suppression with latency proportional only
to the longest configured stop sequence.

## Verify

- API regressions cover string/array forms, empty values, and the four-sequence
  limit.
- Scheduler regression proves a two-token stop remains buffered, terminates on
  match, produces no blocking tokens, and streams only the terminal Done event.
- Single-token EOS regression now also proves the EOS token is suppressed.
- `cargo test -p smid-runtime`: 59 passed.
- Runtime clippy `-D warnings`, formatting, and diff integrity pass.

## Next

Run the full workspace gate and push. Continue backpressure/error-path hardening
and benchmark-report evidence without launching paid compute.
