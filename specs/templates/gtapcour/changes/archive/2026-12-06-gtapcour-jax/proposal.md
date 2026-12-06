# GTAPCOUR on the family (JAX) backend

## Why

GTAPCOUR runs on Pyomo only. Its five FTA runs need 16/32 steps to close
qiw(sgp,MOR), which takes 4.5 minutes a run on Pyomo, past the 3-minute cap
(ADR-0014), so the Pyomo parity holds that cell to an exception. The family
backend runs the same blocks as arrays with no Pyomo model: a scratch run at
5af4aeda walked ftenfenr in 16/32 steps in 0.78 minutes with every cell
within the tolerance and no exception.

## What changes

- `Gtapcour(backend="family")` builds the blocks on gtap6's family route
  (`gtap6.family.build_family`) with the Pyomo single-period model's fixed
  cells and dropped zero-data rows; Pyomo stays the default.
- The parity harness runs either backend; on the family backend the five
  FTA runs are walked in 16/32 steps and compared with no exception.
- Family tests: the skill's rungs, every recorded run against GEMPACK at the
  maintainer's tolerance, and against the Pyomo route cell by cell.

## Issues

MAR-274 (after PR #326, which merged the Pyomo parity).

## Impact (areas, ADRs)

`templates/gtapcour`. Relies on ADR-0011 (one driver fed by a recipe) and
ADR-0014 (the Pyomo time cap); creates no ADR.
