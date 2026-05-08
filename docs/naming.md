# Naming

## Smid

**Smid** — Old Norse / Norwegian / Swedish for "forge" or "smith."

The metaphor: raw material (frozen model) goes into the forge, the smith works it (analysis, approximation, specialization), finished tool (inference binary) comes out. Connotes craft, durability, irreversibility of the AOT process.

Fits the existing portfolio aesthetic (neul, skelf, grite, brat, kvorum, grund, tråd, kontor): four letters, hard consonants, Nordic root.

## Pronunciation

- **smid** /smiːd/ — like English "speed" with `m` instead of `p`. Single syllable, long vowel.

## Codename vs. product name

The codename for the project is `smid-rs`. The product can be renamed at v1.0 launch without disrupting development. If naming is contested at launch, we treat the rename as a marketing decision; the technical artifact keeps the codename internally.

## Alternates considered

- **Korn** (kernel/grain) — direct mapping to GPU kernels, but has metal-band association.
- **Glød** (ember/glow) — heat metaphor for compute, but harder to type.
- **Vass** (sharp) — captures sharpening of models, but less distinctive.
- **Slank** (slim/lean) — captures compression, but feels diminutive.

Smid won on the combination of (a) connotation fit (forge / smith captures the AOT manufacturing metaphor), (b) Nordic-portfolio fit, (c) typeable on both Mac and PC keyboards without diacriticals, and (d) Google-able.

## What "Smid" means in code

When you see `smid` in Rust types, paths, command-line tools, file extensions:

- `smid` (lowercase) is the CLI binary name.
- `smid-rs` is the codename for the codebase.
- `Smid` (PascalCase) is the canonical type prefix in Rust (`SmidIr`, `SmidBinary`, etc.).
- `.smid` is the file extension for a compiled binary.
- `.smid-ir` is the file extension for a serialized IR archive.
- `SMID\0` is the magic header bytes in the rkyv archive convention.

## What it doesn't mean

- "Smid" isn't an acronym. We don't have a backronym.
- It isn't related to the SMID coordinate system in MR (the Sliding Margins of Internal Decoupling, or whatever the medical literature is using these days).
- It isn't an English word.

## See also

- [00-vision.md](00-vision.md) — what the forge is forging.
