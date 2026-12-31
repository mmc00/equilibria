# The doctor looks at every year of MANAGE

## Why

`equilibria.doctor.check_run` said "optimal" and nothing else for a MANAGE run: the template kept no
measurement of the years it solved. `equilibria doctor manage` looked at one shock, one year and one
backend. A solver that says "optimal" without solving was reported as solved: the start point of a
year keeps Walras' law, so Walras does not see it, and only the equations do.

## What changes

- Every solved year keeps a `RunCheck`: the Walras gap read from its row, the worst equation and
  the changes of sign. A year with an open equation is not `optimal`.
- `RunCheck` has `sign_changes` and `every_row`; the GTAP checks do not change.
- `equilibria doctor manage` compares the two backends, and looks at several years when the data
  have them.
- The guide explains the dynamic calibration.

Measured to 2030 on JAX (`ghg_target_10`, `vat_up_2016`): the worst equation is 1.7e-10 off, against a
limit of 1e-6, and the largest Walras gap is 2.7e-8 of GDP, against 1e-5.

## Issues

MAR-404.

## Impact (areas, ADRs)

`templates/manage`, the doctor. ADR-0011.
