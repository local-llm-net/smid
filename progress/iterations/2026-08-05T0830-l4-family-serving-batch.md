# L4 family serving batch

## Batch result

- `ce30316d-0039-4c9c-8eb0-2b69b20383af` served TinyLlama/TinyLlama-1.1B-Chat-v1.0 successfully on L4 instance `46865045`, Vast offer `36610194`, for `$0.0331`.
- `ef2d9c4b-d937-405f-8dd2-b447beaa3ae1` served microsoft/Phi-3-mini-4k-instruct successfully on L4 instance `46865451`, the same offer class, for `$0.0362`.
- Both cells fetched the immutable L4 policy, proved a ready `sm_89` CUDA engine, returned the exact requested model identity with non-empty coherent assistant text, published logs and OK markers, and released compute. Total batch spend was `$0.0693`; no active Vast instances remained.

## Runtime evidence

- TinyLlama loaded 355 kernels and 22 policy-addressable decode groups. It retained 262,512,640 of 4,400,193,536 host-weight bytes, a 94.0% reduction. Its 28-token prompt produced 32 completion tokens; enqueue-to-first-token was about 32.7 ms and end-to-end request time was about 335.4 ms, approximately 95 generated tokens/s.
- Phi loaded 579 kernels. Its graph exposes 128 multi-node groups but no supported end-to-end decode megakernel group, so the L4 policy correctly enabled zero decode groups while retaining independent packed-GEMV and indexed-prefill decisions. It retained 394,801,152 of 15,284,318,208 host-weight bytes, a 97.4% reduction.
- Phi's 9-token prompt produced a 30-token completion ending naturally. Enqueue-to-first-token was about 84.9 ms and end-to-end request time was about 1.008 seconds, approximately 29.7 completion tokens/s.
- These rates are single-request trace observations used for product-path validation, not controlled comparative L4 benchmark claims.

## Coverage delta

Policy-backed live serving now passes Qwen2, Llama-family, and Phi checkpoints on L4. The synthetic confidence matrix additionally covers Llama 3, Mistral, Qwen 3, Gemma 2, and Gemma 3 decode topologies; the remaining product gap is compiling and serving representative real checkpoints for those families, followed by controlled concurrency/performance gates.
