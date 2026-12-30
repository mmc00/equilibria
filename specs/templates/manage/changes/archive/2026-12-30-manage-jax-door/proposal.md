# JAX in the MANAGE door

## Why

JAX was reached with an internal path only, and a false solution with every sign right passed
every check.

## What changes

- The recipes take the solver and the strategy of the model's backend, so
  `MANAGE(..., backend="family")` is the only change to an exercise of `equilibria.manage`.
- `replicate(name, backend="family")`.
- `check_steps(ex)`: the same exercise with shorter steps, and the cells that changed.
- The requirement that MANAGE has no door is removed: it has one.

Not here: the years after 2015 in the door, and stored executables between runs.

## Issues

MAR-368.

## Impact (areas, ADRs)

`templates/manage`. ADR-0011, ADR-0012.
