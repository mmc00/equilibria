# GTAP 6.2 on the family (JAX) backend

## Why

GTAP 6.2 runs on Pyomo only, and `gtap6_20x41` takes about 14 minutes per run
there, past the 3-minute Pyomo cap (ADR-0014): its parity is untested. The
family backend runs the same blocks as arrays with no Pyomo model.

## What changes

- `Gtap6(backend="family")` builds the blocks on the generic family route
  (`build_arrays`, `GenericFamilyPeriodModel`) with the Pyomo single-period
  model's fixed cells and dropped zero-data rows; Pyomo stays the default.
- `newton_family_relative`: the family twin of `newton_relative` (rows scaled
  by their size at the start point).
- A family parity test against every recorded GEMSIM run (the unchanged
  `compare_run` bounds) and against the Pyomo route, cell by cell.

## Issues

MAR-274 (stage after PR #313, `feat/gtap6-levels`).

## Impact (areas, ADRs)

`templates/gtap6`. Relies on ADR-0011 (one driver fed by a recipe) and
ADR-0014 (the Pyomo time cap); creates no ADR.
