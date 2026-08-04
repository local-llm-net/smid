# L4 batch crossover policy

## Expanded confidence run

- Run `1c18c2bf-8b29-43bf-909e-6b059fbea890` completed on L4 instance `46781144`, Vast offer `45699409`, for `$0.0410`.
- The artifact exercised source `f5e9ec849c6a348e0952ffd3cdd9589f71287a3c`; teardown found zero Smid-labelled instances and skipped one unrelated account instance. No persistent volume was configured.
- L1 passed `44/44`, L2 passed `17/17`, all six single-request families and all 30 continuous-batch cells completed, and `experiment_failures` was empty.

## Evidence-derived L4 decisions

- Enable packed BF16 GEMV: every shape cleared the `1.03x` gate, with minimum paired speedup `1.0536x` and maximum relative MAD `0.039`. Arm-local conditioning removed the prior order-dependent `0.829` MAD artifact.
- Enable indexed greedy prefill: `1.8842x` paired speedup, relative MAD `0.007`, and `77,121x` less D2H traffic.
- Keep exact prefill K=16: K=32 minimum paired speedup was `0.9777x`.
- Keep split decode for every batch-1/2/4/8/32 cell. At batch 16, enable the one-launch path for Llama/Mistral (`1.0686x`), Llama 3 (`1.0691x`), Qwen 3 (`1.0737x`), and Gemma 3 (`1.2136x`). Keep the split path for Qwen 2 (`0.7506x`) and Gemma 2 (`0.8860x`).
- Batch 32 regressed for every topology, confirming the megakernel has a narrow occupancy crossover rather than monotonic scaling. Policy remains per-family and exact live batch size.

## Productization

- Compiled policy source is the newest successful L4 document above. It was uploaded as immutable key `artifacts/runtime-policy/89/891bc0abcf94b59dd277509bc0de6c3a1c3d472179c7f96f7b091f65ccbae479`.
- Added `runtime-policy` as a first-class content-addressed storage artifact. Publication parses and validates `smid.runtime-policy.v1` before opening storage, preventing malformed dispatch policy from entering the bucket.
- H100 preflight found no healthy compatible spot offer after quarantining `34930664`, `43189292`, `41819336`, and `41555524`; no H100 instance was provisioned. The cross-SKU gate remains incomplete rather than reusing known-dead hosts.

## Next implementation batch

Wire immutable runtime-policy keys into deployment campaigns so onstart fetches the policy, verifies the expected content key, exports `SMID_RUNTIME_POLICY` and `SMID_GPU_SKU`, and proves the accepted L4 dispatch decisions through a live serving run. Continue H100 confidence as soon as a compatible offer exists outside quarantine.
