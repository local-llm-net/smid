# parallelized-workstream-l2-gpuemu
kind: iteration   agent: lead   ts: 2026-06-24T09:12:28Z
git_sha: 8756217
files: [crates/smid-orchestrate/src/orchestrator.rs,crates/smid-orchestrate/src/progress.rs,crates/smid-bench/src/runner.rs,campaigns/l4-bench.yaml,campaigns/l2-real.yaml,docs/development/gpuemu-integration.md,Dockerfile.build]

Parallelized workstream (user asked: "Why can't we use subagents and
actually parallelise the development") + L2 gate + gpuemu evaluation.

Fanned out three subagents (worktree isolation for the write-slices):
- Slice B (p50): ReproProtocol.measured_runs now drives an outer loop
  in run_benchmark/run_smid_benchmark; ttft/throughput reported as p50
  of per-pass means. +4 unit tests, 11 bench tests pass. Public sigs
  preserved. (6cf598b)
- Slice D (L4 draft): campaigns/l4-bench.yaml — release-gated draft
  (placeholder keys prevent accidental runs), H100 SXM 80GB, baselines
  vLLM/SGLang/TRT-LLM, $5/$40 ceilings justified in-file. (f98b6a2)
- onstart.log root-cause: corrected my own misdiagnosis. My stdin
  `cat | aws s3 cp -` change was the regression (awscli v1 aws-chunked
  streaming vs B2); HEAD's local-file form works (proven by the FAIL
  run's captured tail). Reverted main.rs to local-file, kept the
  durable mitigation — fetch onstart.log immediately on Success and
  embed into report.md (84b700d). Success-path capture still reads
  "not captured" (aggressive B2 lifecycle on logs/ keys; deferred fix
  = host-minted presigned-PUT URL). FAIL-path capture works.

L2 fingerprint GPU validation (Slice A) — the Phase-1 inter-op gate.
First attempt (dfababb1, $0.0051) FAILED on a glibc mismatch: native
host build (glibc 2.39) won't load on the vast.ai ubuntu-22.04 box
(glibc 2.35, "GLIBC_2.38 not found"). Rebuilt via
scripts/build-linux-docker.sh inside rust:1.85-bullseye (glibc 2.30,
<= every target per Dockerfile.build) -> binary f75f65a1. Re-ran L2
(7f7b5042): Success, $0.0029, 109s. Two-layer MatMul fingerprint
(A->MatMul(W0)->MatMul(W1)->C, n=4/8/16) passes cleanly on the new
binary; no divergence, no tolerance bumps. L2 modules are MatMul->MatMul
so the (MatMul,Elementwise) fusion rule can't fire here — fusion stays
validated at L1 (12/12). (c48926f)

gpuemu: user asked to evaluate Skelf-Research/gpuemu (their own
research tool) and recommend updates. Key finding: gpuemu is a
kernel-correctness harness (fp64 oracle + op-schema fuzzing + PTX
lint), NOT a GPU emulator — it does not execute kernels, so it does
not by itself remove smid's vast.ai dependency. Two value paths: (A)
stronger L1 validation quality on the same GPU execution (fuzzing
catches the dormant bug classes smid has shipped: RMSNorm single-
element reduction, fused-matmul W-indexing, emit_norm LayerNorm-vs-
RMSNorm, flash-attention rescale); (B) a functional PTX interpreter
in gpuemu executing smid's emitted PTX on CPU -> local $0 sub-second
L1 iteration (the strategic prize). Six ranked updates + phased plan
recorded in docs/development/gpuemu-integration.md (8756217). User
chose to write up the plan first and defer the direction decision.

349 tests passing (was 342; +4 p50, +3 mirror_report, etc.), flag-off
bit-identical. No orphans after the runs. /tmp filled mid-session by
a 523G runaway e2e_worker.log (not smid; another process) — truncated
on operator approval, 566G free.
