# Qwen2.5-7B L4 scale gate

## Result

- Run `51f6d950-44d7-4843-8aa0-19ad7020526f` succeeded on L4 instance `46871881`, Vast offer `45699409`, for `$0.0568`.
- The 15,238,812,677-byte artifact loaded on a 24 GB L4, promoted all 197 weighted matmuls, loaded 535 CUDA kernels, and reached readiness after 338 seconds.
- The immutable L4 runtime policy loaded for the Qwen2 topology. Batch-one decode correctly retained the split path (`enabled_decode_groups=0`).
- Host-weight retention fell from 30,462,466,048 bytes to 2,181,322,752 bytes, a 92.8% reduction and below the explicit 2.25 GB release guard.
- Health proved 28 decode-attention groups, 140 multi-node groups, a 32,768-token KV capacity, exact model identity, CUDA execution, and ready tokenizer/chat-template assets.
- The exact-model chat path produced 32 coherent tokens from a 35-token prompt. Enqueue-to-first-token was approximately 313.6 ms; end-to-end request time was approximately 2.156 seconds, or 14.8 generated tokens/s. This is a serving trace, not a controlled baseline comparison.
- The Smid instance was released. The only later active account instance was an unrelated `rullur-builder` on an RTX 3060, which the Smid cleanup boundary left untouched.

## Decision

The validated 7B binary/model/policy tuple is ready for a controlled L4-vs-vLLM measurement on the same L4 SKU. This removes H100 marketplace availability from the immediate critical path while preserving exact-SKU and acceptance-policy honesty.
