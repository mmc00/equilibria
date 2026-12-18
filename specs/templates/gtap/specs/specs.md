# templates/gtap specification

Last synced: 2026-12-17

## Purpose

The GTAP template: the GTAP v7 model built from blocks, its three periods
(`base`, `check`, `shock`) and the multi-period driver that prepares and solves
them. It exists so that a GTAP experiment is written as data (closures, shocks)
and not as edits to the model.

## Scope

`src/equilibria/templates/gtap/` and `src/equilibria/blocks/gtap/`
(`specs/areas.toml`). Only the requirements that an open or closed change has
touched are written here; the rest of the area is not yet specified.

## Requirements

### Requirement: The shock lives in the ShockBlock
Source: ADR-0003, #113, change tariff-to-shock-block

A shock must be written into the `shock` cells of the ShockBlock instruments
with `shocks.apply_shock` before solving; the driver must read it from the model
(`shocks.shock_of`) and must not receive it as an argument. Both `mode="gtap"`
and `mode="altertax"` accept it.

### Requirement: Default tariff shock
Source: change tariff-to-shock-block, paper section 2.3

When the model carries no shock, the driver must write a 10% import tariff into
the `shock` cells of `imptx` with `apply_shock`, as GAMS fixes `tm`: in
`mode="gtap"` +10% on the power 1+t of every route, the domestic diagonal
included; in `mode="altertax"` the rate times 1.1. No equation is rebuilt and no
solved value is patched after the solve.

### Requirement: A uniform shock on an instrument
Source: change uniform-shock, MAR-227

`shocks.uniform(pct)` may replace the cell map of an instrument in a shock
(`{"imptx": uniform(3)}`). `apply_shock` and the family `apply_shock` must
expand it, on the built model, to every `shock` cell of that instrument that
can take a shock, each at `pct` with the instrument's GEMPACK kind, all or
nothing, and must raise `ValueError` when no cell can take it. In
`mode="gtap"`, `{"imptx": uniform(10)}` must write the same cells and values
as the default tariff shock.

### Requirement: An imptx shock cell must be read by a live row
Source: change tariff-to-shock-block

`check_shock_cell(m, "imptx", cell)` must accept a cell when
`eq_pmeq[cell, 'shock']` is active, or, when it is not, when
`eq_xweq[cell, 'shock']` is active and reads the `imptx` Var of that cell
(ifSUB=1, macro M_PM); it must raise otherwise.

### Requirement: A model without the ShockBlock is rejected
Source: change tariff-to-shock-block, ADR-0001

The `GTAP` template must raise `ValueError` before any build or solve when asked
for a model without the ShockBlock (`builder="monolith"`, the monolith
`GTAPMultiPeriodModel`): there is nowhere to write the shock, the default tariff
included (`tests/templates/gtap/test_gtap_recipe.py::test_bad_builder`).

### Requirement: results() reports every % variable of GTAP v7
Source: change results-every-variable, MAR-345

`equilibria.gtap.results()` must give a table for every % variable of `gtapv7.tab`
(RunGTAP 3.75) that a GEMSIM run moves, except those `gtap7_report.excluded()` names
with a reason (policy instruments and the terms-of-trade decomposition). Cells whose
level before the shock is 0 must be listed in `GTAPResults.undefined`. On the recorded
GEMSIM runs of `nus333` the tables must match GEMSIM within 0.05 pp, or within the
bound `tests/gtap/test_results_every_variable.py` names for the variable.
