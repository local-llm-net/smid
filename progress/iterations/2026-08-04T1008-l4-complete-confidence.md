# L4 complete confidence and expanded learning batch

## Paid evidence

- H100 run `23a92e51-0b21-415a-a60b-2fedcf8c2700` reached onstart and died while fetching the binary. The controller reaped instance `46773178` after the 30-second dead-host grace at `$0.0870`. Preflight selected offer `41555524`; add it to the H100 exclusion set.
- L4 run `6fc34d2c-7202-4ea8-bf45-18c13efb828a` completed on instance `46773328` for `$0.0372`. Total batch spend was `$0.1243`; post-run inventory found zero Smid-labelled instances and no persistent volume was configured.
- The immutable input was source `b72af0527e509dcc43155b177304f55ac6f5d605`, binary key `artifacts/smid-binary/b8/b815c9e409077b87548e47b12469257eb8955320dfba57703a61e780af485dd4`.

## L4 result

- Physical CUDA L1: `44/44`; semantic family L2: `17/17`; retained experiment failures: zero.
- All six batch-1 families and all 18 batch-2/4/8 cells executed with numerical parity. The policy compiler's paired result keeps the megakernel baseline at batch 1 (`0.1140x` minimum) and continuous batch (`0.2529x` minimum). Raw batch-8 ratios reached `0.9823x` for Gemma 2, making larger live batches the next discriminating experiment.
- Exact prefill K=32 remains baseline (`0.9965x` minimum paired speedup).
- Indexed terminal-row greedy prefill is accepted at `1.7313x` paired speedup while reducing D2H traffic by `77,121x`.
- Packed BF16 GEMV showed a `1.0898x` geometric-mean ratio, but policy correctly requested more evidence because relative MAD reached `0.829`.

## Harness findings and changes

- Policy assessment duplicated the obsolete single-request launch expectation for the batched split arm. It now accepts only the physical production contract: zero nested fusion counters plus one KV-append and one batched-attention launch per step.
- Raw standalone/GQA GEMV samples formed an order-dependent sawtooth: the first arm in each AB/BA pair was about three times faster because it inherited its own weight allocation in L2 from the preceding pair. Each arm is now primed immediately before its timed sample, and launch counters isolate only the measured invocation.
- The next confidence schema expands continuous batches to 2/4/8/16/32 across all six families: 30 independently gated cells. Runtime policy carries all six live tiers including batch 1, while the reader remains compatible with prior 18-cell v1 documents.
- Telemetry and local run journals now persist `provider_offer_id`, eliminating inference when quarantining unhealthy marketplace hosts.

## Next experiment

Build and pin one portable artifact for the accumulated control and measurement changes. Run the expanded H100/L4 batch with H100 offers `34930664`, `43189292`, `41819336`, and `41555524` excluded and L4 offers `36579966` and `45699395` excluded. The batch should determine the megakernel crossover at 16/32, settle packed-GEMV promotion using conditioned samples, and validate exact offer attribution on both success and failure paths.
