# Delta: templates/manage

## ADDED Requirements

### Requirement: Every solved year is checked
Source: MAR-404, change manage-doctor-years, ADR-0011

Each year a recipe solves must be measured on both backends and kept on `model.run_checks`, which
`equilibria.doctor.check_run` reads.

- WHEN an equation of the year is off by more than 1e-6 THEN the year is not `optimal`, whatever the
  solver said: MANAGE is a square system, with no corner where a row may stay unmet.
- WHEN the Walras gap is measured THEN it is read from its row, not from the level of `walras`.
- WHEN a quantity or a price changes sign from the year before THEN `check_run` names it.
- WHEN `equilibria doctor manage` runs with JAX installed THEN it compares both backends on the same
  shock; with data of several years, it also checks each year of an emission target.
