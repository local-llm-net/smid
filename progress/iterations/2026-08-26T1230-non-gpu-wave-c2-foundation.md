# Non-GPU Wave C2 foundation

Date: 2026-08-26

## Intent

Finish remaining non-GPU foundation after Waves A–C so Wave D (GPU
measurement) can start without ops or bundle-contract gaps.

## Changes

- Bundle-first runtime policy: `smid compile --runtime-policy` embeds
  policy bytes/hash; engine load order is env → embedded → defaults; SKU
  may come from bundle `target_sku` when env is unset.
- `smid adapter validate --adapter native-openai|vllm` fail-closed on the
  capability manifest; `ADAPTER_VLLM` shared spelling; vLLM consumer still
  roadmap.
- Selection summary embeds per-node choices; real deployment loads require
  `target_sku`/`target_sm`.
- Object-store smoke onstart uses host-minted presigned PUT/GET only — no
  `AWS_*` export or awscli on the rented box.
- `smid-dispatcher` removed from the Cargo workspace; source archived with
  `RETIRED.md`. Provider docs point at `smid-cli`.

## Evidence

Local `cargo check` / unit tests on the touched crates. No paid GPU spend.

## Next

Wave D: exact-L4 preflight + saturation + Nsight attribution before any
kernel optimization bet.
