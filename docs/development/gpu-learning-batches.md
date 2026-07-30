# GPU learning batches

GPU spend should answer several related questions per provisioned machine, not
validate one source edit at a time. A batch is cut only after local references,
real-model topology tests, CUDA 12.6 source compilation, workspace tests, and
strict telemetry are green.

## Next confidence batch

Pin one pushed source SHA and one content-addressed portable binary, then run:

1. **Cross-SKU L1 correctness** on H100 and L4. Run the complete kernel matrix,
   currently 37 cases, with strict CUDA dispatch. The new discriminating cases
   cover biased/unbiased QKV fusion, attention-owned K/V persistence, and
   standard RoPE folded into attention over multiple cache steps.
2. **Real-graph L2 fingerprints** for Qwen2.5, Llama/Mistral-compatible
   standard RoPE, and a scaled-RoPE family that must retain the fallback path.
   This separates fusion errors from ingestion or model-family errors.
3. **Paired A/B performance measurements** on the same hosts and inputs:
   exact BF16 device residency with fusion disabled, then enabled. Record
   kernel counters, output-pool reuse, TTFT, decode tokens/s, batch throughput,
   and GPU identity. A fused run is invalid if its required static topology or
   launch counter is absent.
4. **Headline L4 only after L1/L2 pass.** Reuse the warmed model/tool cache,
   compare against the pinned baseline, and retain both successes and misses as
   immutable run reports.

## Batch decision rules

- Do not provision for a change that lacks a numerical case capable of
  detecting its specific failure mode.
- Keep H100 and L4 results separate; never average architecture-specific
  regressions into one number.
- Promote a fusion by measured end-to-end improvement, not launch count alone.
  RoPE-attention fusion may trade two launches for repeated current-K rotation
  under GQA, so the A/B result decides whether it remains enabled.
- If one case fails, upload its source, PTX, launch telemetry, reproducer, and
  first divergent boundary while the remaining matrix continues.
- Package once per confidence batch, not once per micro-change.
