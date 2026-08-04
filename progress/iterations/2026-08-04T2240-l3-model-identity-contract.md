# L3 model-identity and response contract

## Policy-backed CUDA readiness proof

- Run `88ba6439-09e5-4cf0-badb-0a68d8fae9b6` reached L4 instance `46834861` on Vast offer `36610194` and stopped at `$0.0338`.
- The fixed deployment script downloaded the 10.1 KiB immutable policy, and the runtime logged `campaign=megakernel-confidence`, `gpu=l4-24gb`.
- CUDA JIT completed in 254 seconds, loaded 459 kernels for `sm_89`, and retained 544,824,832 of 1,976,131,072 host-weight bytes.
- `/health` passed with a CUDA execution target, ready tokenizer and chat template, 120 fusion groups, 32,768-token cache capacity, and the bounded 256 MiB device-output pool.
- The chat probe then received HTTP 404 because it requested the historical placeholder model `smid`; the server correctly requires its loaded identity, `Qwen/Qwen2.5-0.5B-Instruct`.
- Serve-log capture remained available, and teardown again found no active Vast instances.

## Product correction

- The L3 OpenAI-compatible request now uses the authoritative `SMID_MODEL_ID` exported from the campaign job.
- The probe now parses `/health` and requires status `ok`, a ready CUDA engine, tokenizer readiness, and chat-template readiness rather than treating any HTTP 200 as sufficient.
- It parses the completion response and requires the returned model identity to match `SMID_MODEL_ID` and the first assistant message to contain non-empty text.
- Dedicated generated-script tests guard model identity, CUDA/asset checks, content validation, and Bash syntax.

## Next experiment

Repeat the same one-cell L4 probe. Success now requires immutable policy fetch, CUDA readiness, exact model routing, non-empty generation, log publication, and clean compute teardown as one atomic deployment proof.
