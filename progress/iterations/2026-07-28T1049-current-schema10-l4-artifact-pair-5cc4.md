# current-schema10-l4-artifact-pair
kind: iteration   agent: codex   ts: 2026-07-28T10:49:16Z
git_sha: 0226c6b
files: [campaigns/l4-bench.yaml:108,dist/smid,build-qwen-v10/model.smid]

## Change
Built and published a portable current Smid binary plus a matching real Qwen2.5-7B-Instruct schema-v10 model, then pinned the L4 campaign to their immutable content-addressed storage keys. The binary was built from pushed commit `0226c6b` in the Bullseye release container; the model was compiled with CUDA 12.6 for `sm_90` from the retained exact Hugging Face checkpoint.

## Why
The paid H100 comparison must execute the current full-attention Qwen path against the current unthrottled vLLM 0.25.1 harness. The prior campaign pins were schema v9 and predated both changes, so another run against them would not measure current project performance.

## Verify
- Binary: 32,103,208 bytes; SHA-256 `665ad2f00b1617fb671c8450db2ff386a05fa36cc0f057d13db7b6253ca5f087`; maximum GLIBC requirement 2.30; local L1 24/24 and L2 14/14 passed through the built artifact (CPU fallback on this non-GPU host).
- Binary object: `artifacts/smid-binary/92/92e792513ea1765d235cde761b2b526b12b41617fc3fb08e3b0ac03964bc2e17`; repeat upload returned already-present with the exact byte size.
- Model: 15,241,280,445 bytes; SHA-256 `6330872c14a4a19da298932ce2b364989ecdb109319573dfc3e0a63d358bfae1`; header reports schema 10 and archive kind 2; embedded cubin lists `smid_generated.sm_90.cubin`.
- Model object: `artifacts/model-weights/f3/f3d2ed757db5d68ceeea4c15f60abd1af9c77ba30f9316b6c89ba0081019b253`; repeat upload returned already-present with the exact byte size.
- Offline dry-run plans exactly two on-demand H100 jobs, each capped at $10 and the session capped at $20, with chat-mixed speedup >=1.7 and long-context speedup >=2.0 plus MMLU >=50 and quality-drop <=0.1.
- Read-only Vast/B2 preflight found both exact objects, zero smid-labelled active instances, no account volumes, and four compatible H100 SXM offers. The cheapest one-GPU offer was $1.4689/hour, giving a $2.94 two-job full-wall projection under the hard $20 ceiling. One unrelated active Vast instance was left untouched.
- Full local gate passed: `cargo test --workspace --no-fail-fast --quiet`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --all -- --check`, and `git diff --check`.
- No paid instance was provisioned and cloud compute spend was $0. Storage changes were only the two immutable objects. Local cleanup removed 8.4 GiB of disposable Rust dev output and the obsolete 15 GiB schema-v9 Qwen build; its remote object remains recoverable. The current schema-v10 build, source checkpoint, release cache, and portable binary remain local.

## Next
A new paid L4 campaign still requires a fresh explicit spend approval. Until then, continue the offline feature/performance audit and prepare the next highest-impact model-family or execution-path improvement against the pinned current artifact pair.
