# generation-semantics
kind: iteration   agent: codex   ts: 2026-07-26T21:22:53Z
files: [crates/smid-runtime/src/scheduler.rs, crates/smid-runtime/src/server.rs]

## Change

Preserved per-request sampling semantics under continuous batching. Decode-ready
requests are now partitioned: greedy requests retain the shared `m=N` engine
path, while temperature/top-k/top-p requests use the logits-returning path with
their request-scoped RNG.

Resolved the model's bundled `eos_token` through its tokenizer and attached the
resulting terminal token ID to each scheduled request. Emitting that token now
finishes generation with `finish_reason=stop`; max-token and KV-page checks no
longer override the reason or allocate another page after completion.

## Why

The batched engine entry returns greedy argmax IDs. Previously, the presence of
another decode-ready request silently changed sampled API calls into greedy
calls. Separately, generation ignored model terminal tokens and always decoded
to `max_tokens`, wasting latency and returning `length` for naturally completed
answers.

Qwen2.5 and SmolLM2 use `<|im_end|>` as the tokenizer-config EOS token, so the
same model-family-neutral resolution works for both local validation models.

## Verify

- Regression: sampled request beside a greedy peer produces the seeded sample,
  while the peer remains greedy.
- Regression: configured stop ID terminates on its first emission with `stop`.
- `cargo test -p smid-runtime`: 49 passed.
- Runtime clippy `-D warnings`, formatting, and diff integrity pass.

## Next

Run the full workspace gate and push the checkpoint. Then harden production
artifact requirements so benchmark/release campaigns cannot silently serve
without a tokenizer or chat template.
