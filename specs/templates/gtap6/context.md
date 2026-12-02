# templates/gtap6 context

Vocabulary lives in `docs/glossary.md`, not here.

## Dangerous files

- `src/equilibria/templates/gtap6/calibration.py` (planned): the tree share
  tables and the CDE `B`; a wrong edge fails no solve, it moves the numbers.
- `src/equilibria/templates/gtap6/steps.py` (planned): the Divisia carry
  between step periods; an off-by-one step silently moves every nominal number.

## Commands

```bash
uv run pytest tests/templates/gtap6 -q
```

## Risks

- `pfactwld` (the numeraire), `ppriv` (in the unemp real wage) and `psave` are
  Divisia indices: no end-point row equals them (end-point gaps measured at
  6.8e-3, 1.2e-4 and 2e-2 points on 3x3).
- A square dataset (3x3) hides numpy axis bugs: test on 10x7 too.
- Zero-data cells are excluded from the comparison by their base data; GEMSIM
  reports non-zero percent changes for them (and uses 0/0 = 0 on 10x7).
- 20x41 is about 325 000 rows: local `slow` only, one run at a time.
