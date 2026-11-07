# ADR 0014 — One bundle, native and vLLM adapters

- Status: accepted
- Date: 2026-08-26

## Decision

The content-addressed `.smid` bundle is the stable product boundary. It will
carry a versioned capability manifest consumed by Smid's native server and a
vLLM adapter. Analysis, selection, weight packing, and artifact identity are
not duplicated per runtime.

## Consequences

Unsupported capabilities fail closed. Adapter-specific data is a versioned
bundle section, not a side directory. The native runtime remains the
performance experiment; the vLLM adapter provides adoption and validates that
the compiler/bundle value is modular. Documentation calls the adapter planned
until an end-to-end test exists.
