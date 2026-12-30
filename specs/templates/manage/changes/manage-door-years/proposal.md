# Every year to 2030 in the MANAGE door

## Why

The template solves 2014 to 2030, a policy over several years and an emission target, all in parity
with GAMS. The door `equilibria.manage` showed 2014 and 2015 only: the rest needed internal modules
and a file of the repository.

## What changes

- The base `gha_gtap9_years` ships in the package (3.2 MB).
- `manage_years`, `policy_exercise` and `target_exercise` are names of the door.
- `results` has a column per year, checks the signs from each year to the next, and has `against`.
- `replicate` runs the recorded GAMS runs to 2030.
- `policy_exercise` checks the shock as `shock` does, before the build.

`pct` in `results` is the change from 2014 to the last year: with one year, the same as before.

## Issues

MAR-368.

## Impact (areas, ADRs)

`templates/manage`. ADR-0012.
