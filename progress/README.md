# Progress log — smid dev loop

An append-only, concurrency-safe journal of the dev loop and the vast.ai / GPU
runs that feed it. This is the persisted artifact behind
[`docs/development/autonomous-loop.md`](../docs/development/autonomous-loop.md);
CLAUDE.md embeds a short snapshot that points here.

## Layout

```
progress/
  README.md          # this file — the subagent protocol
  CURRENT.md         # regenerable rollup (the CLAUDE.md snapshot source)
  runs/              # one file per GPU run, auto-written at run completion
    <ts>-<run_id>.md
  iterations/        # one file per dev-loop iteration, written by subagents
    <ts>-<slug>-<shortuuid>.md
```

- `runs/` entries are written **automatically** by `smid orchestrate` when a
  run finishes (a per-run summary, linked to the full `runs/{run_id}/report.md`
  mirrored in the object store).
- `iterations/` entries are written **manually** by a subagent or the lead
  after a code change / fix / decision.
- `CURRENT.md` is **regenerated**, not appended — run `scripts/progress.sh
  rollup` to refresh it.

## The one rule: append-only, never edit

Every writer creates **one new file with a unique name** and writes it
**atomically** (temp file + rename in the same directory). No file is ever
edited in place. This is what makes the log safe for multiple concurrent
subagents: two agents logging at the same instant get two different files (the
`<shortuuid>` suffix guarantees it), and there is nothing to merge or clobber.

- **Don't** edit an existing entry. If a run or iteration needs a correction,
  log a new entry that supersedes it and links the old one.
- **Don't** hand-edit `CURRENT.md` or CLAUDE.md's Progress section. Append entry
  files; the lead runs `progress.sh rollup` to refresh the snapshot.

## Filename scheme

`YYYY-MM-DDTHHMM-<id-or-slug>-<shortuuid>.md`, UTC. Examples:
- `runs/2026-06-17T1423-3f9a1b2c-....md` — a run entry (run_id is unique per run)
- `iterations/2026-06-17T1501-matmul-tensorcore-fix-a3f2.md`

## How to log an iteration

```sh
# Pipe the body (the ## Change / ## Why / ## Verify / ## Next sections):
scripts/progress.sh log \
  --kind iteration \
  --slug matmul-tensorcore-fix \
  --agent claude-1 \
  --run-id 3f9a1b2c \
  --file crates/smid-codegen-cuda/src/kernels.rs:142 <<'EOF'
## Change
Switched the bf16 matmul tile guard from `>=` to `>` so tile-aligned shapes
dispatch to WMMA.
## Why
L1 was failing on M=4096,K=4096: the guard skipped the fast path for the exact
aligned shape it was meant to catch. Failing run: runs/3f9a1b2c/report.md.
## Verify
smid orchestrate --campaign campaigns/dev-loop.yaml --layer L0 --layer L1 \
  --only-tag kernel:matmul-tensorcore --confirm-spend  →  all green, $0.04.
## Next
Re-enable the fusion #[ignore]d tests (task #63) now that the tensor-core path
is stable.
EOF
```

Without a piped body, `$EDITOR` opens on a template pre-filled with the
frontmatter.

### Iteration entry shape

```
# <slug>
kind: iteration   agent: <name>   ts: <UTC ts>
run_id: <if tied to a run>   git_sha: <smid commit>
files: [path:line, ...]
## Change
## Why
## Verify
## Next
```

The `## Next` section of the latest iteration is what `rollup` surfaces as the
"Next" block in `CURRENT.md`, so keep it actionable.

## How to view

```sh
scripts/progress.sh show                  # newest-first, all entries
scripts/progress.sh show --last 10
scripts/progress.sh show --kind run        # only runs/
scripts/progress.sh show --kind iter       # only iterations/
```

## How to regenerate the rollup

```sh
scripts/progress.sh rollup                 # rewrites progress/CURRENT.md
```

Idempotent and safe under concurrent runs (last-writer-wins is fine — the
output is a pure function of the entry set).

## Run entries (auto)

Written by the orchestrator + CLI at run completion. You do not write these by
hand. Shape (local summary; the object-store `runs/{run_id}/report.md` carries
the full detail):

```
# L1 · nightly · Success

- run_id: `3f9a1b2c-...`
- instance_id: `vast-...`
- pos: 3/12
- model / gpu / workload / layer
- tags: kernel:matmul-tensorcore
- spend_usd: 0.04
- started / finished
- report: `runs/3f9a1b2c/report.md`
## Outcome
Success
## Failure reason        # only on failure
```

## Object-store mirror

Every run also writes the full report to `runs/{run_id}/report.md` in the
object store (B2) — the canonical, cross-machine, dedupable record. The local
`progress/runs/` entry is a convenience view + the git-checked-in journal. Use
`scripts/progress.sh sync` to see which remote run reports are not yet present
locally.