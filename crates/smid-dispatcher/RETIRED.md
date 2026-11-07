# Retired from the workspace

`smid-dispatcher` is an archived legacy CI provider/cost substrate. It is
**not** a Cargo workspace member and is not built.

Paid L4 campaigns use:

- `smid-orchestrate` for ceilings, heartbeats, and job lifecycle
- `smid-cli`'s `VastAiProvider` for vast.ai provisioning and onstart

Do not re-add this crate to the workspace or wire new call sites here.
Git history remains the archive if anything needs to be recovered.
