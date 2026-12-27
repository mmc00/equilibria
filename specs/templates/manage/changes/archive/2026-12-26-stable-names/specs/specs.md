# Deltas: stable names

## MODIFIED Requirements

### Requirement: MANAGE Ghana one-year run from blocks
Source: change manage-template, ADR-0001, ADR-0011

`MANAGE` must build MANAGE-WB for `gha_gtap9` from blocks on Pyomo, and
`Exercise(MANAGE()).run()` must run the recipe `manage_one_year`: period
`2014` (`calibrate`, not solved) and period `2015` (`step`, solved with IPOPT),
with the active equation families and row instances of the GAMS 2015 solve
(9,452 rows).

### Requirement: ManageTemplate stays pending until it has a closure class
Source: change manage-shocks-and-door, ADR-0012

`MANAGE` must be listed in `core.door.PENDING`, with the reason that it has
no closure class of its own, until a real closure switch exists (MAR-269). Its
pieces (`MANAGE`, `manage_one_year`, `shock_exercise`, `manage_shock_year`,
`SHOCKS`) are used from `equilibria.templates.manage`.
