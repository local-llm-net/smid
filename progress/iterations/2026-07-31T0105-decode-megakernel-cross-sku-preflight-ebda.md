# decode-megakernel-cross-sku-preflight
kind: iteration   agent: codex   ts: 2026-07-31T01:05:25Z
files: [crates/smid-cli/src/vastai_provider.rs:282,crates/smid-cli/src/main.rs:1850,crates/smid-orchestrate/src/layer.rs:31,campaigns/l1-real.yaml:1,campaigns/l2-real.yaml:1]

## Change
Published the confidence-batched decode-megakernel runtime from pushed commit 9d2affc and pinned strict H100 SXM plus NVIDIA L4 L1/L2 campaigns to its immutable object. Added a first-class l4-24gb Vast mapping, refreshed the verified-host H100 market ceiling, corrected preflight to report the effective per-SKU hourly ceiling, and widened the explicitly selected L1/L2 guards enough to cover image pull, CUDA JIT, and the full matrix while retaining independent per-job/session teardown limits.

## Why
The first read-only preflight found no L4 offer because the raw-name fallback accidentally reused a dollars-per-job guard as a dollars-per-hour market filter. After fixing L4, live H100 availability showed the old $2.50/hour rate filter was stale. The previous $0.20 L1 cap could also terminate an H100 before a 38-case CUDA/JIT batch completed. These were control-plane blockers, not kernel failures, and preflight caught all of them before spend.

## Verify
Portable Bullseye binary: 32,240,424 bytes; SHA-256 0941346ed72d9dd492117d116e7d5727d9ec55be30fd5238295d3109b51062bf; maximum GLIBC requirement 2.30; smid 0.1.0. Published key artifacts/smid-binary/22/2252ebd618fb90f4194f06655aaf61a1900325dc6d9eb2d7ae1cee13b606d25a in bucket smid-test. The artifact passed local CPU-fallback L1 38/38 and L2 14/14. SKU tests 8/8, orchestrator tests 51/51, targeted Clippy with warnings denied, formatting, campaign dry-runs, and diff checks passed.

Final read-only L1 preflight: exact binary present; zero active and zero smid-labelled Vast instances; zero volumes; one compatible H100 SXM offer at $2.0720/hour and two L4 offers from $0.2681/hour; projected full-wall spend $0.39 under a $1.50 hard session ceiling. L2 projected $0.78 under $3.00 with the same markets. No instance or volume was provisioned and compute spend was $0. An earlier pre-scheduler artifact added 32.24 MB but is not pinned; content addressing prevents overwrite or ambiguity.

## Next
Run the four-job strict CUDA confidence ladder in order (H100/L4 L1, then H100/L4 L2), preserving architecture-specific results and failure bundles. Only after both layers pass, run paired megakernel-disabled/enabled performance measurements on the same hosts; keep headline L4 behind its release gate.
