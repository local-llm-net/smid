# packed-bf16-gemv-confidence-batch
kind: iteration   agent: root   ts: 2026-08-01T09:41:52Z
files: [crates/smid-codegen-cuda/src/kernels.rs:347,crates/smid-runtime/src/engine.rs:479,crates/smid-component-tests/src/l1.rs:2059,crates/smid-cli/src/main.rs:1099]

## Change

Added an independently gated pair-loaded companion to the production BF16-weight decode GEMV. Pair-aligned K widths now emit `smid_kernel_<id>_gemv_packed`; `SMID_PACKED_BF16_GEMV=1` selects it at engine compile time while the scalar kernel remains the default and odd K widths never emit or select the packed symbol. The companion reads adjacent weights through aligned `__nv_bfloat162` loads while retaining F32 activations and F32 `fmaf` accumulation.

Integrated the hypothesis into the existing cross-SKU confidence batch instead of scheduling a one-off run. Each H100/L4 provision now alternates independently compiled scalar and packed engines on `1x4096x4096` attention-width and `1x11008x4096` MLP-expansion projections, records raw timings and numerical deltas, and recommends enablement only when every shape meets the paired speedup and stability gates. The telemetry reader remains backward-compatible with older confidence documents and reports missing packed telemetry as `collect-more`.

Added a retained diagnostic source dump and documented the flag, numerical caveat, per-SKU promotion policy, and four-experiment confidence batch.

## Verify

- `cargo test --workspace`: pass across all workspace crates and doc tests.
- `cargo clippy --workspace --all-targets -- -D warnings`: pass.
- `cargo check --workspace --all-targets`: pass.
- `cargo test -p smid-cli confidence_analysis_tests`: 8/8 pass, including every-shape enablement, regression retention, numerical rejection, and legacy-document behavior.
- `cargo test -p smid-component-tests`: 24 pass, 4 diagnostic tests ignored.
- `cargo test -p smid-codegen-cuda`: 88 pass before the diagnostic-only test was added; the later workspace run reports the same 88 pass plus one ignored source dump.
- `cargo test -p smid-runtime bf16_gemv`: 2/2 pass.
- Generated `/tmp/smid-packed-bf16-gemv/bf16-gemv.cu` contains both scalar and packed production symbols, pair-per-lane iteration, aligned `__nv_bfloat162` load, and two F32 FMAs. A local CUDA-container compile could not be completed in this iteration because the host test binary requires GLIBC 2.39 while the CUDA 12.6 image provides an older runtime and subsequent container starts stalled; the same packed-load CUDA primitive already cleared sm89/sm90 compilation in the preceding megakernel iteration. Current default remains scalar pending the paid cross-SKU confidence batch.
- `cargo fmt --all -- --check` and `git diff --check`: pass.
- Paid GPU spend: $0.00; no Vast instance or volume was provisioned.

## Next

Commit and push the source, build a portable artifact from that exact pushed SHA, repin `megakernel-confidence`, and run read-only H100/L4 preflight. The next intentional paid batch should collect all four paired experiments in two architecture-level jobs rather than renting per micro-change. Promote packed GEMV only if both projection shapes clear numerical, sample-stability, and speedup gates independently on H100 and L4; otherwise retain scalar dispatch and use the telemetry to choose the next lane/layout iteration.
