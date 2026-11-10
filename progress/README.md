# Progress evidence (archived in Git)

Smid no longer keeps the full paid-run and iteration journal in the working
tree. That bulk obscured the research-testbed focus after the commercial thesis
was retired.

## Where the history went

- `progress/runs/` and `progress/iterations/` through 2026-11-10 live in Git
  history. Recover with:

```bash
git log --oneline -- progress/runs progress/iterations | head
git show HEAD~1:progress/runs/   # adjust revision as needed
git checkout <old-sha> -- progress/runs/<file>.md
```

- Retained headline numbers are summarized in [docs/STATUS.md](../docs/STATUS.md).
- Decision to delete the working-tree journal: [ADR 0018](../docs/adr/0018-research-testbed-restructure.md).

## If you add new evidence

Prefer a short note under `docs/research/` or an ADR when the result changes a
binding claim. Optional paid reproductions may write local artifacts under
`.cache/smid/`; do not reintroduce a large checked-in journal without a clear
research need.
