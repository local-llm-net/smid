# Policy-backed L4 serving proof

## Successful deployment

- Run `660f6a4a-7351-4b35-be3c-4f2c8290bc28` succeeded on L4 instance `46836119`, Vast offer `45699407`, for `$0.0337`.
- The immutable `megakernel-confidence` L4 policy loaded, CUDA JIT targeted `sm_89`, and 459 kernels became ready after 257 seconds.
- Health proved the exact Qwen2.5-0.5B identity, CUDA execution, tokenizer and chat-template assets, 120 fusion groups, a 32,768-token KV capacity, and a bounded 256 MiB output pool.
- Host-weight retention fell from 1,976,131,072 bytes to 544,824,832 bytes, a 72.4% reduction.
- The exact-model OpenAI-compatible request consumed 35 prompt tokens and generated 32 coherent assistant tokens. From scheduler enqueue to the first token was approximately 23.9 ms; the complete 32-token request finished in approximately 200.3 ms, or about 160 generated tokens/s end to end. These are serving-trace observations, not the controlled L4 baseline benchmark.
- The response contract verified model identity and non-empty content before the OK marker. Teardown found no active Vast instances and no persistent volume was used.

## Product status

The L4 runtime policy is now proven through immutable fetch, model-specialized CUDA compilation, health, scheduler admission, autoregressive generation, OpenAI-compatible serialization, log publication, success telemetry, spend accounting, and clean teardown.

## Next learning batch

Run TinyLlama and Phi as a two-cell L4 serving batch using the same portable runtime and L4 policy. This widens architecture coverage while retaining one-model-per-job failure isolation and the existing per-job/session cost guards.
