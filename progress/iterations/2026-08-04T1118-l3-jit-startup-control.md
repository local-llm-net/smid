# L3 cold-JIT startup control

## Live policy-backed serving evidence

- Run `1ba12212-343e-4585-90ad-93b5f34587ff` reached L4 instance `46783637` on Vast offer `45699407` and stopped safely at `$0.0195`.
- The onstart fetched the immutable L4 runtime policy, loaded the 996,567,643-byte Qwen2.5-0.5B `.smid` model with 290 weights, initialized its tokenizer and chat template, and selected CUDA JIT for `sm_89`.
- The engine began promoting all 169 weighted matmuls to the BF16 path. The fixed 120-second L3 health loop then emitted rc=2 while compilation was still active; this was a control-plane cold-start timeout, not a provider, storage, model, or policy-fetch failure.
- Teardown verified zero remaining Smid instances. The run did not use a persistent volume.

## Control-plane correction

- Increased the bounded L3 readiness window to 600 seconds, within the existing 1,800-second L3 wall and cost guard. This covers eager model-specialized CUDA JIT without weakening the campaign spend ceiling.
- Added immediate process-death detection so a crashed server does not consume the expanded readiness window.
- Added one-minute progress snapshots from the serve log during cold start.
- `fail_capture` now uploads `/var/log/smid-serve.log` on every exit and terminates the background server, closing the prior observability and cleanup gaps.
- Regression coverage asserts the 600-second bound, process liveness check, failure log upload, and server cleanup. Full workspace tests, formatting, and Clippy pass.

## Next experiment

Rerun the same single-cell policy-backed L4 serving canary. A successful result must prove `/health`, an OpenAI-compatible chat completion, authoritative L4 policy loading, and clean teardown before widening the serving matrix to the next major model families.
