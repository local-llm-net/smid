# request-contract-context
kind: iteration   agent: codex   ts: 2026-07-26T21:32:53Z
files: [crates/smid-runtime/src/api.rs, crates/smid-runtime/src/engine.rs, crates/smid-runtime/src/server.rs]

## Change

Added OpenAI-compatible `max_completion_tokens` input support and fail-fast
validation for empty models/messages/roles, zero completion budgets, invalid
temperature/top-p ranges, and zero top-k.

Exposed the compiled model's rotary context limit and reject requests when
prompt tokens plus requested completion tokens exceed it.

Rendered chat prompts are now encoded with `add_special_tokens=false`.
HuggingFace chat templates already insert BOS/EOS and role-control tokens;
running the tokenizer post-processor again could duplicate BOS for
Llama/Mistral-family tokenizers.

## Why

Invalid controls previously entered the scheduler and could yield one token for
`max_tokens=0`, silently disable malformed sampling, or fail deep in KV-cache
execution. Double special-token insertion changes the exact model input and can
materially degrade cross-family quality despite correct weights and kernels.

## Verify

- API regressions cover the current completion-token alias and invalid ranges.
- Context regression covers exact-boundary acceptance and overflow rejection.
- Tokenizer regression installs a BOS post-processor and proves rendered chat
  encoding does not apply it a second time.
- `cargo test -p smid-runtime`: 57 passed.
- Runtime clippy `-D warnings`, formatting, and diff integrity pass.

## Next

Run the full workspace gate and push. Then perform local checkpoint-family
compile/preflight coverage and improve any unsupported configuration findings
without spending GPU budget.
