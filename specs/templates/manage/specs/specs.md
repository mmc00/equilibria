# templates/manage specification

Last synced: 2026-11-30

## Purpose

The MANAGE-WB template: the World Bank's single-country recursive-dynamic CGE
model built from blocks, with its data reader, its calibration and its recipe.
It exists so that MANAGE runs in equilibria and gives the same numbers as its
GAMS reference (`data/manage/`).

## Scope

`src/equilibria/templates/manage/` and the door `src/equilibria/manage/`
(`specs/areas.toml`). The shared blocks it uses live under
`src/equilibria/blocks/` and belong to their own areas.

## Requirements

### Requirement: MANAGE Ghana one-year run from blocks
Source: change manage-template, ADR-0001, ADR-0011

`ManageTemplate` must build MANAGE-WB for `gha_gtap9` from blocks on Pyomo, and
`Exercise(ManageTemplate()).run()` must run the recipe `manage_one_year`: period
`2014` (`calibrate`, not solved) and period `2015` (`step`, solved with IPOPT),
with the active equation families and row instances of the GAMS 2015 solve
(9,452 rows).

### Requirement: Calibration read from the GAMS run, in solve units
Source: change manage-template, ADR-0008

The calibration must read MANAGE's calibrated parameters and 2014 levels from
the `GHA_BaU.gdx` of the reference run, converted to GAMS's solve units, and
must not read any 2015 level of a free cell. The Python model must work in
solve units.

### Requirement: The 2015 step reproduces GAMS's year update
Source: change manage-template, ADR-0008, `data/manage/gams/inc/solve/resLastYear.inc`

Before the 2015 solve, the recipe's steps must set the exogenous 2015 cells and
the 2015 start point as GAMS's `iterloop.inc` and `resLastYear.inc` do,
including the upstream quirks (`tPaf` copied only for exported goods,
`nshrGDP` only for `f`).

### Requirement: Parity with GAMS in every cell
Source: change manage-template, ADR-0008, ADR-0009

Every variable cell of 2014 and 2015 must match the reference
`reference("gha_gtap9", "gams", form="mcp", task="baseline", year=2015, mcp_solver="nlpec-ipopt")`
through `compare/maps/manage.yaml`, at the tolerance the maintainer sets after
the measurement. Every family on both sides must be paired or declared
one-sided in `compare/maps/manage_names.yaml`.

### Requirement: Shocks reproduce GAMS's shock runs
Source: change manage-template, ADR-0003, ADR-0008, `data/manage/gha_gtap9_shocks`

`shocks.shock_exercise(name)` must run each of the five shocks of `SHOCKS`
(`tariff_half`, `vat_up`, `oil_price`, `agri_labour`, `gov_spending`) with the
recipe `manage_shock_year`: the shock file's changes and the cells it fixes
(`hold_cells`) applied after the year step, in the order of `run.gms`. Every cell
of both years must match the shock's recorded GAMS run through
`compare/maps/manage.yaml`. A shock whose single solve does not converge from the
baseline (`tariff_half`, `oil_price`) must be applied in IPOPT steps of its
`steps` field, never by loosening a tolerance.

### Requirement: The equilibria.manage door
Source: change manage-template, ADR-0012

`equilibria.manage` must satisfy the door contract of `core.door` and be listed
in `DOORS`: `load`, `ManageTemplate`, `ClosureConfig`, the recipe factory
`manage_one_year`, `Exercise` (the core's) and `results`, plus the shock pieces
`shock_exercise`, `manage_shock_year` and `SHOCKS`. Each name must be the same
object as in `equilibria.templates.manage`, except `load`, `results` and
`ClosureConfig`. `ClosureConfig` is descriptive only: MANAGE's closure is held by
the template's free masks and the shock's hold cells.
