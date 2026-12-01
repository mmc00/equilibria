# Reading GAMS's instance and the residual harness

Worked example: `src/equilibria/templates/manage/convert.py`, `residuals.py`, `parity.py`;
tests in `tests/templates/manage/` (`test_convert.py`, `test_names.py`, `test_residuals.py`,
`test_square.py`, `_helpers.py`).

## What CONVERT gives (record it for every GAMS reference)

Run the model with `convertMCP on` (or the equivalent) at the start and at the solution. You get:

- `<run>_dict.txt`: `eN name(idx)` for every row and `xN name(idx)` for every column. This is the
  ground truth of the instance under the run's switches (MANAGE: 167 families active of 235 defined).
- `<run>_scalar.gms`: rows `eN.. expr =E= expr;` over `x1..xN` and the levels `xN.l = v;` (a zero is not written).

Rows are GAMS's own residuals, in GAMS's solve units and row scaling (each row divided by a lagged level,
the `s()` macro). The sign is the original `lhs - rhs` with the divisor folded into the coefficients.

## Count the instance

1. `read_dict(path)` then `instance(names)`: rows per family, as a set of index tuples.
2. Total must equal the dictionary's N. A family absent from your blocks, or present with a different
   index set, shows here and nowhere else: residual tests only see cells that exist.
3. Check each name in a domain against the GDX's sets before reading it as an alias: `fmPar` in
   `e_pfmSup(fmNestFmp(fmPar, actFmp))` was a subset, not an alias.
4. GDX names keep the declaration's case; key dicts by the GDX name and compare GAMS names case-insensitively.

## Name the columns before writing a block

Print one CONVERT row per family with `xN` replaced by dictionary names (a 20-line script). Read the
signs, the branch (an elasticity of 0 or +Inf is a different row) and the scale variable. Everything in
the MANAGE port that passed at the first run had this printout first.

## The residual harness

- `ConvertRows` translates each CONVERT row to a Python function of `x` (CONVERT scalar files use only
  `xN`, `+ - * / **`, numbers, `eps` and a few intrinsics). It is the GAMS-side evaluator.
- `block_residuals(pyomo_model, families)` is ours, at the values the model holds.
- Compare them at three points: GAMS's start point, GAMS's solution, and a shaken point (every column times
  `1 + 0.05 sin j`, `0.01 cos j` where it is 0). At the start many families are exactly 0 on both sides, so
  the start alone is a weak test; the shaken point checks forms and scales.
- The floor at the solution is GAMS's own noise (MANAGE: 3e-9, `SOLUTION_FLOOR` in `_helpers.py`). Do not
  loosen it; if one row sits at it, compare our row with GAMS's own row (gap), not with 0.
- Every group gets a mutant (a wrong sign, a wrong row scale) that must fail, at the point that exercises it.
  A kink or a branch may not bind at the shaken point: think about which point reaches each branch.

## Units and scalings

Pick one unit system (GAMS's solve units) and convert in one place (`rescale.py`). A fixed variable's `.lo`
is never rescaled and its `.l` is, so `to_solve_units(.l) == .lo` over every fixed cell tests the rescale
table; the CONVERT solution tests it over every free cell. Partly rescaled domains show as one corner off
by a constant factor. Never guess an intrinsic: run a 10-line GAMS job that `put`s values (owner's OK to
run), and compare to 1e-17 (`intrinsics.py`, `data/manage/manage_intrinsics`).

## Reference traps (GDX and GAMS)

- Run the record-count check on every symbol type: symbol-table `records` vs elements read, sets too.
- `read_variable_values` returning `{}` with no error: the reader stopped at an empty label `''`.
- Set elements with text desynchronise a naive decode; keep 1-D sets as lists (duplicates exist).
- `kill_equ.inc`-style files remove bounds after every solve: a `.fx` cell then reads (lo -inf, up v), so
  `lo == up` misses it. Grep the reference for `kill=` and `.lo = -inf` between solve and unload.
- GAMS acronyms in a GDX are numbers (1.64e303); guard on the recorded value.
- A cell in no row keeps the level assigned before the solve: look for the last assignment before it.
