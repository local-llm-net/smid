# ADR 0013 — Dedicated Qwen2.5-7B on L4 as the launch niche

- Status: superseded for commercial framing by ADR 0017 (research niche retained)
- Date: 2026-08-26

## Decision

Smid's first product serves stable dedicated Qwen2.5-7B fine-tunes on NVIDIA
L4. L40S is the next validation target. Other architectures and devices remain
internal modules, not preview promises.

## Rationale

The prior broad compiler/platform story obscured the customer and scattered
optimization across targets. A fixed model, workload, and GPU makes the
specialization hypothesis falsifiable while retaining clean internal target
and adapter boundaries.

## Consequences

Roadmap items must support the niche or a named reusable boundary. CPU, AMD,
multi-node, arbitrary-model, training, and generic compression work cannot
block preview. The niche is revisited after partner discovery and the exact
L4 decision gate.
