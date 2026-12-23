# Model checks on any GTAP dataset

## Why

The four properties a solved CGE model must have (the data are an equilibrium, the
equations hold after a shock, Walras, homogeneity) were measured on 12 datasets with a
private script. A user cannot run them on their own data.

## What changes

- `equilibria doctor --gtap DATA` and `equilibria.doctor.check_gtap` run the four
  checks and exit with 1, or return a failed `Check`, when one does not hold.
- The family Newton solver shoots a camera point, `"newton_start"`, with the largest
  residual before the solve. A run without a camera evaluates nothing more.

## Issues

MAR-295, MAR-297 (part of both).

## Impact (areas, ADRs)

`solver`. Relies on ADR-0011 (driver and recipe) and ADR-0012 (one door per model).
