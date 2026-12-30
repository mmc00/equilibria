# Deltas: gtap6-welfare-bound

## MODIFIED Requirements

### Requirement: Parity with GEMSIM in every cell
Source: change gtap6-levels-template, change gtap6-welfare-bound, ADR-0008, ADR-0009

Every compared cell with non-zero base data of every reported variable must
match the reference's `sl4dump.har` (percent changes on the `check` level,
`(change)` variables as ordinary changes, `(linear,change)` variables as path
sums) and `updated.har` (values), for every `gemsim` reference of the three
datasets, at the tolerance the maintainer sets after the measurement. A cell of the
EV or its decomposition (`EV`, `EV_ALT`, `CNT*`, `WEV`, `WEV_ALT`) must be within
1e-7 of its region's base income (the smaller one's in a cell of two regions).
