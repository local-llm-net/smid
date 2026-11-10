# Progress evidence (archived in Git)

The working tree no longer carries the full paid-run and iteration journal.
That volume competed with the library / ecosystem positioning after the
commercial thesis was retired.

## Where history lives

- `progress/runs/` and `progress/iterations/` through 2026-11-10 are in Git
  history:

```bash
git log --oneline -- progress/runs progress/iterations | head
git checkout <old-sha> -- progress/runs/<file>.md
```

- Headline retained numbers: [docs/STATUS.md](../docs/STATUS.md)
- Working-tree journal removal: [ADR 0018](../docs/adr/0018-research-testbed-restructure.md)

## Adding evidence

Prefer a short note under `docs/research/` or an ADR when a result changes a
binding claim. Optional paid reproductions may write local artifacts under
`.cache/smid/`. Do not reintroduce a large checked-in journal without a clear
research need.
