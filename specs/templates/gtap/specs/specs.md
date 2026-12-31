# templates/gtap specification

Last synced: 2026-12-30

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
Source: change tariff-to-shock-block, change retire-the-monolith, ADR-0001

The `GTAP` template must raise `ValueError` before any build or solve when asked
for a builder that is not one of the block builders (such as `builder="monolith"`,
the single-file model deleted in MAR-402): without the ShockBlock there is nowhere
to write the shock, the default tariff included
(`tests/templates/gtap/test_gtap_recipe.py::test_bad_builder`).

### Requirement: results() reports every % variable of GTAP v7
Source: change results-every-variable, MAR-345

`equilibria.gtap.results()` must give a table for every % variable of `gtapv7.tab`
(RunGTAP 3.75) that a GEMSIM run moves, except those `gtap7_report.excluded()` names
with a reason (policy instruments and the terms-of-trade decomposition). Cells whose
level before the shock is 0 must be listed in `GTAPResults.undefined`. On the recorded
GEMSIM runs of `nus333` the tables must match GEMSIM within 0.05 pp, or within the
bound `tests/gtap/test_results_every_variable.py` names for the variable.

### Requirement: A wrong base does not load
Source: MAR-330, change load-time-data-checks

`GTAPParameters.load_from_har` must raise one `ValueError` that names the file and lists
every problem it finds in it, before any calibration, when a set is missing or empty; when
a header the model needs is missing, has another size or other labels than `sets.har`, is
not a number, or has a sign it cannot have; or when an identity of the flows is off by more
than 0.01 % of the account and more than 1,000 dollars. The identities are costs and sales
of an activity, supply and uses of a commodity, imports and their uses, cif and fob values,
transport margins, world saving and investment, and regional income and spending. For each
one, the message must give the worst cell, both sides and the gap.

- WHEN a base recorded in `data/gtap7/`, or the updated base of a recorded GEMPACK run, is
  checked THEN it passes.
- WHEN one flow is 1 % off THEN the load fails and names the account and the cell.
- WHEN a flow is wrong only before or after tax THEN it loads: it balances, at another
  tax rate.

### Requirement: A GTAP v7 base in GDX with wrong data does not load
Source: MAR-330, change gdx-load-time-data-checks

`GTAPParameters.load_from_gdx`, and `load_from_gdx` of its flows and of its elasticities, must
make the checks of `load_from_har`, with the same limits, and raise one `ValueError` that names
the file and lists the problems in it. `SUBPAR` is required. A cell with a label that is not in
the sets, and a name that is not in capitals, must be errors.

- WHEN a base of `data/gtap7/9x10/` is read THEN it loads.
- WHEN a cell is absent THEN it is zero: GDX does not write the zeros.
- WHEN the flows have no elasticities, in their file or in `default-9x10.gdx` next to it, THEN
  the load fails.

### Requirement: A GTAP v7 base gives the same parameters from GDX as from HAR
Source: MAR-379, change gdx-same-parameters-as-har

`GTAPParameters.load_from_gdx` must give the sets, elasticities, flows and tax rates that
`load_from_har` gives for the same base. The kind of each factor must come from the sets
`ENDWM` and `ENDWS` of the file, or of the file of sets next to it (`sets-9x10.gdx` for
`basedata-9x10.gdx`); a fixed factor is in neither `mf` nor `sf`. With no such set, a factor
with an `ETRAE` (without one, land) must move in part, natural resources must be fixed, and
the rest must move freely.

- WHEN `data/gtap7/9x10/`, or 10x7 written as GDX, is read from the two formats THEN the
  parameters are equal.
- WHEN `ESUBG`, `RORFLEX` or `ESUBS` is not 1, 10 or 1, or a `SUBPAR` is zero, THEN the value
  of the file is used.

### Requirement: A shock Newton does not reach is tried in steps
Source: changes shock-retry-in-steps (MAR-371) and shock-steps-halved (MAR-370)

On the family backend, `gtap_static()` without `shock_steps` must solve the shock in one
go. When that solve does not converge it must warn, put the shock period back at the point
the solve started from, and solve the shock in steps of half of it. A step that does not
converge must be tried again at half its length from the last point solved, down to 0.0625
of the shock. The Pyomo backend and a run with `trade_balance` (ALTERTAX, where one failed
solve fails the run) must keep their one solve.

- WHEN the one solve converges THEN there is no second one and no warning.
- WHEN the step from 0.5 to 1 does not converge THEN 0.75 is solved next, from 0.5.
- WHEN a step of 0.0625 does not converge either THEN the period reports the status of that
  step, with the shocked cells at the full shock.

### Requirement: The named closures solve a unit elasticity exactly
Source: change exact-unit-elasticity, MAR-367

`GTAPClosureConfig.gtap_default()`, `unemp()` and the `gtap7_gempack` closure must solve a
CES nest whose elasticity is exactly 1 as Cobb-Douglas, as GEMPACK does. The field default
of `GTAPClosureConfig()` must stay `unit_sigma="gams"`, which solves it at 1.01 as the GAMS
model of 2018.

- WHEN a named closure is given `unit_sigma="gams"` THEN it solves those nests at 1.01.

### Requirement: Tiny activities can be left out of a base
Source: change drop-tiny-activities, MAR-370

`load(source, drop_below=x)` must leave out every activity that sells less than `x` million
dollars, with what is left without a supplier or a buyer, and move the other flows as little as
possible for their size so that every account of the load-time data check holds. The check must
run again on the result. Tax rates must not move, and a warning must list what was dropped and
the largest relative move of a flow over 1 million dollars. Without `drop_below` the base must
load as it is.

- WHEN the accounts do not hold after the drop THEN the base does not load.
- WHEN no activity is under the limit THEN no flow changes.
- WHEN a flow would change sign THEN it is an error that asks for a lower limit.

### Requirement: The EV is split into its sources as GEMPACK does
Source: change welfare-decomposition

`equilibria.gtap.welfare_decomposition` must give, for each region of a solved exercise,
the contributions of `gtapv7.tab` section 11-5: allocative (by tax), endowment,
technology (by type), population, terms of trade and investment-saving, with the EV of
`regional_ev` and the residual between the two. The contributions must not be adjusted to
sum to the EV. Pyomo and JAX runs must give the same numbers. A run it cannot split (a
Johansen run, `capFixDp`, a path that did not watch the run to its end) must raise an
error that says why.

- WHEN a recorded GEMPACK run is solved in the four steps of `replicate`, THEN every cell
  of the headers `A`, `A2` and `C1` of its `decomp.har` is matched within 4e-5 of the
  region's income.

### Requirement: The shock's steps follow GEMPACK's path
Source: change welfare-decomposition

`gtap_static(shock_steps=...)` must move each shocked cell on a straight line in levels
from its value in `check` to its value in `shock`, and shoot `"shock step"` with its
share to the run's camera after each solved step.

### Requirement: Investment can keep fixed regional shares
Source: change fixed-investment-shares, MAR-403

Under `savf_flag="capShrFix"`, on Pyomo and on JAX, each region's net investment must stay
at its benchmark share of world net investment, as in GEMPACK with `RORDELTA = 0`. The
solution must not depend on the residual region.

- WHEN a recorded GEMPACK run of `RORDELTA = 0` is solved in four steps, THEN every cell of
  the headers `A`, `A2` and `C1` of its `decomp.har` is matched within 4e-5 of the
  region's income.
- WHEN the world's net investment is zero in the data, THEN it raises an error.
