# GPU learning batches

GPU spend should answer several related questions per provisioned machine, not
validate one source edit at a time. A batch is cut only after local references,
real-model topology tests, CUDA 12.6 source compilation, workspace tests, and
strict telemetry are green.

## Next confidence batch

Pin one pushed source SHA and one content-addressed portable binary, then run:

1. **Cross-SKU L1 correctness** on `h100-sxm-80gb` and `l4-24gb`. Run the
   complete kernel matrix, currently 44 cases, with strict CUDA dispatch. The
   new discriminating cases cover biased/unbiased QKV fusion, attention-owned
   K/V persistence, deterministic cross-warp ArgMax ties/non-finite fallbacks,
   Gemma 2 score soft-capping, and standard RoPE folded into attention over
   multiple cache steps. The
   newest four-step Qwen 3 case uses 16 Q heads, 8 KV heads, head dimension
   128, hidden size 1024, and learned per-head Q/K RMSNorm gamma vectors. It
   crosses the full BF16 QKV→Q/K RMSNorm→RoPE→attention boundary with every
   projection above the production promotion threshold. A companion Gemma 3
   case uses four Q heads, one KV head, head dimension 256, factor-8 linear
   RoPE, and the maximum supported 1024-thread GQA block. A Llama 3 case uses
   its production 32-Q-head, 8-KV-head, 128-wide topology and canonical static
   factor-8 piecewise-wavelength schedule.
2. **Real-family L2 fingerprints.** The 17-case suite includes Qwen2.5
   learned-bias QKV→RoPE→GQA, Llama/Mistral standard RoPE, Llama 3
   piecewise-scaled RoPE, and Gemma 3 Q/K Norm→linear-RoPE. Every attention graph runs with
   a request-local KV cache; strict mode requires a real CUDA attention+KV
   persistence launch rather than accepting compiled-but-unused kernels. This
   separates fusion errors from ingestion or model-family errors.
3. **Paired A/B performance measurements** on the same hosts and inputs:
   exact BF16 device residency with `SMID_FUSED_DECODE_MEGAKERNEL` disabled
   then enabled across production-shaped standard Llama/Mistral, Qwen 2 bias,
   Llama 3 scaled-RoPE, Qwen 3 Q/K RMSNorm, Gemma 2 score-softcap, and Gemma 3
   Q/K RMSNorm + linear-RoPE topologies at batch 1, then the same six-family
   matrix at continuous-batch sizes 2, 4, and 8. Compile each family once,
   alternate both arms at every request count, and require the physical launch
   counters to remain one versus two per decode step rather than scaling with
   the number of requests. Also measure exact prefill with
   K=16 then K=32 tiles over attention and MLP projection shapes; scalar then
   pair-loaded BF16 decode GEMV over standalone attention/MLP, fused-SiLU MLP,
   and fused-GQA QKV topologies; and
   full-logits then indexed greedy-prefill boundaries.
   Alternate arm order, exclude warmups, and record raw samples, kernel
   counters, numerical differences, transfer bytes, and GPU identity. A run is
   invalid if its required topology, launch counter, bit-exact prefill output,
   or request-token parity is absent. Confidence schema v2 retains every
   successful cell and a structured failure for every unsuccessful cell;
   independent family, batch-size, prefill-shape, and GEMV-topology cells keep
   running after a peer fails.
4. **Headline L4 only after L1/L2 pass.** Reuse the warmed model/tool cache,
   compare against the pinned baseline, and retain both successes and misses as
   immutable run reports.

## Batch decision rules

- Do not provision for a change that lacks a numerical case capable of
  detecting its specific failure mode.
- Keep H100 and L4 results separate; never average architecture-specific
  regressions into one number.
- Promote a fusion by measured end-to-end improvement, not launch count alone.
  The megakernel must clear the threshold independently on every required
  model-family topology; use the minimum paired median and maximum relative
  MAD, never a cross-family average.
  The full decode megakernel removes the repeated current-K rotation and all
  Q/K/V intermediates and uses architecture-tiered coalesced projection rows
  per warp (four on Ada, two on Hopper) with packed BF16 pair loads on aligned
  decoder widths,
  plus one block-shared half-head RoPE table so every frequency and sine/cosine
  pair is evaluated once across all Q heads and rotates Q/K in place,
  cooperative score reductions for warp-aligned heads, and one online-softmax
  scalar owner per Q head. It stages all 16 score reductions and the matching
  sequential softmax coefficients before value accumulation, reducing a full
  cache tile from 65 block barriers to four. A sequentially reused K/V tile is
  intentionally excluded after it raised register tiers and added a barrier.
  One block per KV head remains the ownership boundary. Continuous decode
  adds only a request grid axis plus the established
  packed per-request K/V pointer/length metadata; each request still owns an
  isolated cache and can carry an unrelated absolute age without splitting
  the model pass. The 30-cell family/request-count matrix at live batch sizes
  2/4/8/16/32 decides the policy
  per model, SKU, and batch-size tier: reliable evidence may either enable the
  one-launch path or retain the two-launch baseline. Missing, noisy, numerically
  divergent, or logical-per-request launch telemetry cannot produce a policy.
  Architecture-specific register tiers and the added shared-memory staging may
  still reduce occupancy.
  Compile accepted evidence with `smid telemetry confidence --policy-output
  <path>` and deploy that immutable `smid.runtime-policy.v1` artifact via
  `SMID_RUNTIME_POLICY=<path>` plus the active `SMID_GPU_SKU`. Runtime dispatch
  selects the full-decode launch by topology and live request count and also
  promotes exact-prefill K=32, packed BF16 GEMV, and indexed greedy prefill
  only when their per-SKU candidate carries an explicit `enable`. Every
  absent/rejected/noisy cell retains its established baseline. The individual
  experiment environment variables remain explicit diagnostic overrides used
  to alternate both arms during confidence runs.
- Promote the wider exact prefill tile only when every measured projection
  class clears the per-SKU threshold. Use the minimum per-shape paired median
  and maximum per-shape relative MAD; do not hide one regression in a
  cross-shape average.
- Promote pair-loaded BF16 GEMV under the same every-shape, per-SKU rule, with
  a strict numerical gate because its pair-per-lane mapping changes F32
  reduction order. Odd K widths always retain the scalar kernel.
- If one case fails, upload its source, PTX, launch telemetry, reproducer, and
  first divergent boundary while the remaining matrix continues. Write and
  upload the complete partial `confidence.json` before returning a non-zero
  status, so orchestration marks the job failed without discarding paid
  learnings from successful or later cells.
- Package once per confidence batch, not once per micro-change.
