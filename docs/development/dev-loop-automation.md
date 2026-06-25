# Claude-Driven Dev-Loop Automation

How a Claude Code session (one lead agent, plus fan-out subagents) drives smid's
dev loop **semi-autonomously**: free iteration on cheap/offline work, batched
unattended runs inside a pre-approved spend envelope, and a hard stop at every
operator gate. This is the *operating model*; the mechanics it sits on are in
[`autonomous-loop.md`](autonomous-loop.md) (the loop + bright lines),
[`vastai-workflow.md`](vastai-workflow.md) (provisioning), and
[`../../progress/README.md`](../../progress/README.md) (the journal protocol).

Read this when you're about to drive more than one fix in a session, spawn
subagents, or set up a batch. For a single fix, `autonomous-loop.md` alone is
enough.

---

## 1. The operating mode, in one paragraph

A **lead** Claude session owns the loop: it reads state from the progress
journal, decides what to work on, and is the only actor that crosses a gate.
For independent work it spawns **subagents** — one per slice (a kernel, a lane,
a campaign cut) — that each do their slice offline and append exactly one
`progress/iterations/` entry. The lead can run a **batch**: a pre-approved set of
campaign runs inside a spend envelope you set up front, surfacing only on batch
completion, a gate, or a ceiling hit. Everything is **resumable** because the
journal + the object-store mirror + the reproducer carry enough state that a
fresh session (after compaction, or a new agent) can reconstruct where things
were and continue without re-running GPU work.

---

## 2. Roles

### Lead (one per session)

The human-facing agent. Exactly one at a time. Responsibilities:

- **Owns the gates.** Only the lead crosses an operator gate (§4) — and only
  after surfacing a plan and getting a human "go." Subagents never do.
- **Owns spend.** The lead launches `smid orchestrate`, tracks cumulative spend
  against the batch envelope (§5), and stops when it's exhausted.
- **Owns the rollup.** After any batch of iteration entries lands, the lead runs
  `scripts/progress.sh rollup` to refresh `CURRENT.md`, and updates the CLAUDE.md
  snapshot when a phase-level fact changes (a layer clears, a gate passes).
- **Owns the dispatch decision.** Reads `smid telemetry triage --last N` +
  `scripts/progress.sh show` to pick the highest-leverage work, then either does
  it inline or fans it out.
- **Reconstructs state on resume.** On a cold start (§6), the lead reads the
  journal before doing anything else.

### Subagent (zero or more, parallel)

A scoped worker the lead spawns for one independent slice. Responsibilities and
limits:

- **One slice, offline.** A subagent works a single fix/analysis that needs no
  paid GPU: edit kernels/engine, run `cargo test`, `smid replay` a reproducer,
  draft a campaign. It does **not** launch `smid orchestrate` against live
  hardware (that's a spend action — lead-only) — though it may build a `--dry-run`
  matrix.
- **One journal entry.** On finishing, it appends exactly one
  `progress/iterations/<ts>-<slug>-<shortuuid>.md` via `scripts/progress.sh log`
  (§3). The `<shortuuid>` guarantees two concurrent subagents never collide.
- **Never crosses a bright line.** All six bright lines (`autonomous-loop.md` §5)
  bind subagents too. A subagent that thinks it needs a gate returns that
  conclusion to the lead instead of acting.
- **Returns a verdict, not a file dump.** Its final message to the lead is the
  conclusion (what changed, did tests pass, what's the suggested next slice) —
  the detail lives in its journal entry and the diff.

**Concurrency is the default for independent fixes.** The progress protocol was
built for it (append-only, unique filenames, atomic writes — nothing to merge).
Fan out when slices don't touch the same files; sequence when they do.

---

## 3. The journal is the shared memory

Every actor reads and writes one append-only journal. This is what makes the
loop both concurrent and resumable.

| Artifact | Written by | When | Read by |
|---|---|---|---|
| `progress/iterations/<ts>-<slug>-<id>.md` | lead or subagent | after a code change / fix / decision | the lead, on resume + for rollup |
| `progress/runs/<ts>-<run_id>.md` | `smid orchestrate` (auto) | at run completion | the lead, for triage |
| `runs/{run_id}/report.md` (object store) | orchestrator (auto) | at run completion | any session, any machine |
| `runs/{run_id}/{capture,reproducer}.json` | the box, on FAIL | on a failed run | `smid replay`, offline |
| `progress/CURRENT.md` | `scripts/progress.sh rollup` (regen) | lead refreshes after a batch | humans + the CLAUDE.md snapshot |

**The one rule (from `progress/README.md`): append-only, never edit.** Two
concurrent subagents get two different files; there is nothing to clobber. A
correction is a *new* entry that links the one it supersedes — never an in-place
edit. `CURRENT.md` and the CLAUDE.md snapshot are regenerated, not hand-edited.

Keep the `## Next` of your latest iteration entry **actionable** — `rollup`
surfaces it as the "Next" block in `CURRENT.md`, and it's the first thing the
next session reads.

---

## 4. The decide-vs-ask matrix

This makes the bright lines and "when in doubt" lists *operational*. Every action
has one of three autonomy levels.

| Autonomy | Meaning | Who |
|---|---|---|
| **AUTO** | Do it without asking. Offline or cheap-and-reversible. | lead or subagent |
| **BATCH** | Allowed unattended *only inside a pre-approved batch envelope* (§5). | lead |
| **GATE** | Stop, surface a plan + cost, wait for a human "go." | lead only (operator approves) |

| Action | Level | Notes |
|---|---|---|
| Edit kernels, engine wiring, harness, telemetry internals, docs | AUTO | gated downstream by L1 |
| `cargo test`, `cargo clippy`, local build | AUTO | |
| `smid replay` a reproducer offline | AUTO | the core offline-fix primitive |
| `smid orchestrate --dry-run` (parse + print matrix) | AUTO | no spend |
| Spawn subagents for independent slices | AUTO | lead decides topology |
| `scripts/progress.sh log` / `rollup` / `sync` | AUTO | journal hygiene |
| `smid storage vastai-orphans` (list-only) | AUTO | always safe |
| Live **L0/L1/L2** run, or a narrow `--only-tag` re-run | BATCH | inside the envelope; AUTO for a single one if the operator OK'd "iterate on L0–L2" |
| Live **L3** run | GATE | end-to-end, paid; ask first |
| Live **L4** run (release-gate benchmark) | GATE | bright line #4 — never in a loop |
| `smid storage vastai-orphans --destroy` | GATE-ish | safe *only* after confirming no live `smid orchestrate` owns the instance (it's session-blind) |
| Widen a cost ceiling (campaign YAML) | GATE | the ceilings are the safety envelope |
| Touch the `Provider` impl | GATE | the one place a bug spends money silently |
| Architectural change: IR, `Algorithm` trait, engine public API, telemetry record shape (breaking) | GATE | open a PR draft, ask for review |
| Anything that could delete `/persistent` | GATE | stop everything; it's paid storage |

When a slice is ambiguous, treat it as the **stricter** level. A subagent that
hits a BATCH/GATE action returns the need to the lead rather than acting.

---

## 5. Semi-autonomous batches

A **batch** is the unit of unattended running. The operator pre-approves a
*shape* and a *spend envelope*; the lead then runs the batch without further
prompting until it completes, hits a gate, or exhausts the envelope.

**Setting up a batch (the lead proposes, the operator approves):**

1. **Scope** — e.g. "fix the 5 L1 failures triage ranks highest; for each:
   replay offline → fix → narrow `--only-tag` re-run."
2. **Layers** — which layers the batch may run live (typically L0–L2; L3/L4 stay
   GATE even inside a batch).
3. **Envelope** — a cumulative dollar cap *for the batch* (must be ≤ the
   session ceiling enforced in `SpendTracker`; the envelope is a self-imposed
   sub-limit, not a way to widen the code ceiling). Plus a stop-after-N-failures
   rule so a systemic break doesn't burn the whole envelope.
4. **Surface conditions** — when the lead must come back: batch done, envelope
   hit, any GATE action reached, or two consecutive runs fail the same way
   (signals a systemic bug, not a per-slice one).

**Running it:** the lead pipelines each item — replay → fix (inline or subagent)
→ commit → narrow live re-run → journal entry — tracking spend after every run.
Independent items fan out; the live re-runs serialize through the lead (it owns
spend). Between runs the lead checks: envelope left? gate reached? same failure
twice? If any, stop and surface.

**Why batches and not full autonomy:** the operator keeps control of the spend
shape and the architectural surface, but doesn't have to babysit each cheap
run. The code-enforced ceilings (`SpendTracker`, per-job + per-session) are the
hard backstop under the soft envelope.

---

## 6. Resumability — cold-starting into a running loop

Any session — post-compaction, a brand-new agent, a different machine — can pick
up the loop because state lives in artifacts, not in context. **On a cold start,
the lead does this before anything else:**

1. **Read the journal.** `scripts/progress.sh show --last 15` (recent iterations
   + runs) and `progress/CURRENT.md` (the rollup + the actionable `## Next`).
2. **Reconcile with the object store.** `scripts/progress.sh sync` lists remote
   run reports not yet local — catches runs a prior session launched but never
   journaled locally.
3. **Check for live work.** `ps -ef | grep 'smid orchestrate'` (a prior
   session's background run may still be polling) and `smid storage
   vastai-orphans` (list-only). **Never `--destroy` an instance a live
   orchestrator owns** — the orphan scan is session-blind and has killed an
   in-flight run before.
4. **Pull any failure offline.** For a failed run, `smid storage list --prefix
   runs/<id>/`, fetch `reproducer.json`, `smid replay` it — no GPU needed.
5. **Resume from `## Next`.** The latest iteration's `## Next` is the handoff.

The load-bearing property: **a paid GPU run never has to be repeated to learn
what it found.** The capture + reproducer + report make every failure
re-diagnosable offline, on any machine, indefinitely.

---

## 7. A worked example (semi-autonomous L1 batch)

```
Operator: "Fix the top L1 kernel failures. Batch envelope $2, L0–L2 only,
           stop if two runs fail the same way."

Lead:
  smid telemetry triage --last 50          # ranks: matmul-tc (3 fails), rope (2)
  → proposes batch: [matmul-tensorcore, rope], replay→fix→narrow-rerun each
  → operator: "go"

  # fan out the offline fixes (independent files)
  ├─ subagent A: replay matmul-tc reproducer → fix kernels.rs → cargo test green
  │              → logs iterations/…-matmul-tc-fix-a3f2.md
  └─ subagent B: replay rope reproducer → fix rope.rs → cargo test green
                 → logs iterations/…-rope-fix-91c4.md

  # lead serializes the live re-runs (owns spend), tracks envelope
  smid orchestrate … --layer L0 --layer L1 --only-tag kernel:matmul-tensorcore
        --confirm-spend          # $0.04 → green        (envelope: $1.96 left)
  smid orchestrate … --only-tag kernel:rope --confirm-spend
                                 # $0.05 → green        (envelope: $1.91 left)

  scripts/progress.sh rollup     # refresh CURRENT.md
  → surfaces: "batch done, 2/2 green, $0.09 spent. Next per journal: re-enable
     fusion #[ignore]d tests. L3 is a GATE — ask before the end-to-end re-verify."
```

The lead never crossed a gate; the subagents never touched spend; every step
left a journal entry; a fresh session could resume from the rollup.

---

## See also

- [autonomous-loop.md](autonomous-loop.md) — the loop, test-layer cake, tags,
  bright lines, CLI reference. **Read first.**
- [../../progress/README.md](../../progress/README.md) — the append-only journal
  protocol this model runs on.
- [vastai-workflow.md](vastai-workflow.md) — provisioning, heartbeats, teardown.
- [cost-model.md](cost-model.md) — `$/successful-test` math behind the envelopes.
- [test-plan.md](test-plan.md) §"When a coding agent works on a crate" — the
  per-crate task-hygiene rules that complement this model.
