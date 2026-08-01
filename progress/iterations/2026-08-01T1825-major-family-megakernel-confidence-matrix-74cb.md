# major-family-megakernel-confidence-matrix
kind: iteration   agent: root   ts: 2026-08-01T18:25:43Z
files: [crates/smid-component-tests/src/l1.rs:1955,crates/smid-cli/src/main.rs:737]

## Change

Expanded the decode megakernel confidence experiment from one Qwen 3 graph to six independently compiled production-shaped topologies: standard Llama/Mistral (32Q/8KV/128d/4096 hidden), Qwen 2 bias (28Q/4KV/128d/3584), Llama 3 scaled RoPE (32Q/8KV/128d/4096), Qwen 3 Q/K RMSNorm (32Q/8KV/128d/4096), Gemma 2 score softcap (16Q/8KV/256d/3584), and Gemma 3 Q/K RMSNorm + factor-8 linear RoPE (8Q/4KV/256d/2560).

Each case compiles once, alternates the split and one-launch arms, starts every trial with a fresh KV cache, checks final output numerics, and records raw timings plus exact launch-counter deltas. Cases are constructed and dropped sequentially, bounding weight residency to the largest single projection. Confidence JSON retains the legacy Qwen 3 field and adds `megakernel_matrix_ab`; new policy uses the minimum paired median and maximum relative MAD across all six families. Missing families collect more evidence, while duplicate/unknown topologies, numerical failures, or launch-contract violations reject the batch.

## Verify

- CUDA 12.6 compiled all six generated production sources for both sm89 and sm90: 12/12 passed with zero spill loads/stores.
- Full-decode registers on sm89: 40 standard Llama/Mistral, 48 Qwen 2 bias, 40 Llama 3, 54 Qwen 3, 40 Gemma 2, 54 Gemma 3. Every sm90 full-decode kernel used 32 registers.
- Confidence policy tests passed 10/10, including every-family minimum-speedup, incomplete-matrix collection, and per-family numerical rejection.
- `cargo test --workspace --locked`: pass across all unit, integration, and doc tests.
- `cargo clippy --workspace --all-targets -- -D warnings`: pass.
- `cargo check -p smid-component-tests -p smid-cli --all-targets`, `cargo fmt --all -- --check`, and `git diff --check`: pass.
- Paid GPU spend: $0.00; no Vast instance or volume was provisioned.

## Next

Commit and push the six-family confidence matrix, then build one portable artifact from the exact pushed SHA and repin the two-SKU campaign. Run offline expansion and read-only artifact/market preflight; keep actual H100/L4 provisioning behind the explicit spend guard.
