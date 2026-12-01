# templates/horridge_simple context

Vocabulary lives in `docs/glossary.md`, not here.

## Dangerous files

- `src/equilibria/templates/horridge_simple/calibration.py` (planned): the tree
  share table; a wrong edge fails no solve, it moves the numbers (ADR-0013).
- `src/equilibria/templates/horridge_simple/steps.py` (planned): the shock kinds;
  `afac` is the reciprocal of the CES shifter.

## Commands

```bash
uv run pytest tests/templates/horridge_simple -q
```

## Risks

- The reference is linearized: GEMSIM gives percent changes accurate to about 6
  figures (3 to 4 in some d100 cells), not levels. Compare against our own
  `check` level times `(1 + x/100)`.
- `xgdp` is a path-dependent Divisia index with no static levels form.
- `xfac_i` as a quantity sum is exact only while every industry pays the same
  factor price (no `ffac(f,i)` shock).
