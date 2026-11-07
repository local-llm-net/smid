# Now

Updated 2026-08-26. This page is the operational source of truth; raw history
lives under `progress/`.

## Goal

Launch a Qwen2.5-7B/L4 dedicated-deployment preview that sustains at least
1.7x pinned tuned vLLM throughput for the exact batch-8 protocol, at matched
quality, from one bundle consumable by both Smid native and vLLM adapters.

## Evidence, not narrative

| Retained measurement | Smid | vLLM | Ratio | Quality |
|---|---:|---:|---:|---:|
| batch 1 exact, run `b28a…` | 15.93 tok/s | 17.43 tok/s | 0.914x | matched |
| batch 8 single-pass, run `5477…` | 33.54 tok/s | paired baseline | below gate | matched |
| batch 8 split-K=8 median | 36.09 tok/s | about 101.4 tok/s | 0.356x | 100 / 100 |
| latest policy run `187a…` | 33.57 tok/s | 101.47 tok/s | 0.331x | 100 / 100 |

The latest policy run failed because the batch-8 policy stopped applying as
the live batch drained. Code now treats policy batch keys as upper tiers, but
no retained paid run after that fix proves the behavior. The product gap from
the best retained Smid row is about 4.8x. L0–L3 readiness does not reduce that
gap and must not be presented as launch progress.

## Immediate work

Foundation Waves A–C are complete. Do not spend on new kernel hypotheses or
paid optimization campaigns until Wave D attribution is done. Attribution is
measurement, not a kernel bet; it still precedes optimization.

### Wave A — honesty and ownership (done)

1. ~~Correct crate ownership docs~~ (`docs/ARCHITECTURE.md`).
2. ~~First-class `l4-24gb` in `CudaTarget`~~ (300 GB/s; distinct from L40S).
3. ~~Exact-only inside `smid-selection`~~ plus approx `can_apply` gated on
   `--experimental-approx`.
4. ~~Real blake3 `WeightEntry` hashes at pack time~~.
5. ~~Dropped unused `smid-ingest` → `smid-cache` dependency~~.

### Wave B — bundle contract (done; vLLM adapter still queued)

6. ~~`.smid` schema v1 capability manifest~~ (`smid.capabilities.v1`); native
   loader fails closed without `native-openai`.
7. ~~Embed `target_sku` / `target_sm`, selection summary JSON, and optional
   runtime-policy bytes/hash in the binary~~. Campaigns may still pin an
   external policy artifact until adapters consume the embedded copy only.
8. Keep vLLM adapter work queued until a second consumer reads the same
   manifest.

### Wave C — ops consolidation (done)

9. ~~`smid-dispatcher` removed from the Cargo workspace~~; live path is
   orchestrate + cli Vast provider. Source remains under
   `crates/smid-dispatcher/` as an archive only.
10. Paid launch remains `cargo xtask launch` (canonical).
11. ~~Campaign onstart uses presigned GET/PUT only~~ — no
    `AWS_ACCESS_KEY_ID` / secret export on rented boxes. Model fetch resumes
    via `curl -C -`.
12. ~~Bundle-first runtime policy~~: `smid compile --runtime-policy` embeds
    policy; engine precedence is env override → embedded → defaults.
13. ~~`smid adapter validate`~~ fail-closed check for `native-openai` /
    `vllm` (vLLM consumer still roadmap).
14. ~~Object-store smoke uses host-minted presigned URLs only~~ — no
    long-lived storage credentials on the rented box.
15. ~~Selection summary embeds per-node choices~~; load requires
    `target_sku`/`target_sm` for real deployment artifacts.

### Wave D — GPU measurement (next; still not kernel fixes)

16. Unchanged exact-L4 preflight via `cargo xtask launch`; retain and validate
    a post-fix saturation paired sample.
17. One Nsight capture; attribute ≥90% of end-to-end Smid time to named
    regions (ADR 0015).
18. Rank only hypotheses whose optimistic bound can move the ~4.8x gap; every
    kernel change needs a predicted upper bound and paired evidence.

### Parallel, not a substitute for the gate

19. Design-partner discovery may run alongside Waves A–D; it does not replace
    attribution or the 1.7x protocol.

## Dated roadmap

| Date | Deliverable | Exit evidence |
|---|---|---|
| complete 2026-08-26 | tooling foundation | `xtask` doctor/dev/HF/storage/Vast/cache paths documented and checked |
| 2026-09-11 | reproducible operator loop | pinned HF input → bundle → Hetzner artifact → Vast preflight without ad-hoc scripts |
| 2026-09-18 | attribution gate | at least 90% of batch-8 Smid time assigned to named regions |
| 2026-10-16 | exact L4 internal alpha | three stable 1.7x paired rows, or a written falsification decision |
| 2026-11-06 | dual-runtime alpha | native and vLLM adapters validate the same bundle manifest |
| 2026-11-27 | design-partner alpha | one partner workload replayed end to end |
| 2026-12-18 | private beta | three partner candidates and an L40S target report |
| 2027-01-15 | public preview | installable artifact, benchmark pack, support boundary, and honest limitations |

Dates are decision points, not permission to waive gates. If the 1.7x thesis is
falsified on October 16, the November work changes to packaging the reusable
compiler/bundle components or stopping; it does not relabel a slower result.

## Risks

- Smid is currently slower than vLLM at the launch workload.
- The existing benchmark spends substantial time installing tools and loading
  models; the readiness path must stay pinned and separated from measurement.
- Campaign and object-store smoke onstart no longer export long-lived storage
  credentials; remaining risk is TTL expiry on long model fetches.
- vLLM adapter semantics are designed, not implemented.
- A 7B/L4 niche may be too small; partner discovery tests this before beta.
