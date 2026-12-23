# templates/gtap6 context

Vocabulary lives in `docs/glossary.md`, not here.

## Dangerous files

- `src/equilibria/templates/gtap6/calibration.py`: the tree share
  tables and the CDE `B`; a wrong edge fails no solve, it moves the numbers.
- `src/equilibria/templates/gtap6/steps.py`: the Divisia carry
  between step periods; an off-by-one step silently moves every nominal number.
- `src/equilibria/templates/gtap6/parity.py`: the tolerance (`TOL_POINTS`,
  `TOL_VALUES`), its VIWS exception (`value_identity_cells`) and its cell
  exceptions (`CELL_EXCEPTIONS`: qfd(Textiles,Crops,JPN) of gtap6_10x7
  tariff_unemp, a Gragg 2-4-6 accuracy case), with their evidence; never loosen one for a run. `cmf.py`: `REFERENCE_STEPS`, the
  20x41 tariff runs compared against GEMSIM's 20-40-60 runs.

## Commands

```bash
uv run pytest tests/templates/gtap6 -q -m "not slow"   # parity needs PyMUMPS (eq-mumps env locally)
PYTHONPATH=src /opt/homebrew/envs/eq-mumps/bin/python -m pytest tests/templates/gtap6 -m "not slow"
```

## Risks

- `pfactwld` (the numeraire), `ppriv` (in the unemp real wage) and `psave` are
  Divisia indices: no end-point row equals them (end-point gaps measured at
  6.8e-3, 1.2e-4 and 2e-2 points on 3x3).
- A square dataset (3x3) hides numpy axis bugs: test on 10x7 too.
- Zero-data cells are excluded from the comparison by their base data; GEMSIM
  reports non-zero percent changes for them (and uses 0/0 = 0 on 10x7).
- 20x41 is 384 195 rows per period, about 14 minutes and 9 GB per run on
  Pyomo, past the 3-minute cap (ADR-0014): tested on JAX only.
