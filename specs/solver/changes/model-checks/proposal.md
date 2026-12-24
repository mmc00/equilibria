# Model checks on any dataset

## Why

The four properties a solved CGE model must have (the data are an equilibrium, the
equations hold after a shock, Walras, homogeneity) were measured on 12 GTAP v7 datasets with a
private script. A user cannot run them on their own data.

## What changes

- `equilibria doctor MODEL [DATA]` and `equilibria.doctor.check_model` run the four
  checks for gtap, gtap6, gtapcour, simple_open, horridge_simple and manage (two of four) and exit with 1, or return a failed `Check`, when one does not hold.
- The family Newton solver shoots a camera point, `"newton_start"`, with the largest
  residual before the solve. A run without a camera evaluates nothing more.

## Issues

MAR-295, MAR-297 (part of both).

## Impact (areas, ADRs)

`solver`. Relies on ADR-0011 (driver and recipe) and ADR-0012 (one door per model).
