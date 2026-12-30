# MANAGE on JAX

## Why

A MANAGE run to 2030 takes about 3 minutes on Pyomo, the cap of a Pyomo run (ADR-0014).

## What changes

- `MANAGE(backend="family")`: the same blocks as arrays, no Pyomo model.
- The recorder reads conditionals (`Expr_if`, comparisons, `abs`), which MANAGE's kinks use.
- `newton_family` can measure rows and columns by their size (`scaled`), take a trust radius
  (`delta`) and stop at rounding (`stall`). The defaults do not change.
- Each year and each shock is walked in steps from last year's solution.

Not here: the JAX backend in the public door `equilibria.manage`, and stored executables between
runs.

## Issues

MAR-368.

## Impact (areas, ADRs)

`templates/manage`, `family`, `solver`. ADR-0011, ADR-0014.
