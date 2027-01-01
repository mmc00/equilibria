# templates/manage specification

Last synced: 2026-12-29

## Purpose

The MANAGE-WB template: the World Bank's single-country recursive-dynamic CGE
model built from blocks, with its data reader, its calibration and its recipe.
It exists so that MANAGE runs in equilibria and gives the same numbers as its
GAMS reference (`data/manage/`).

## Scope

`src/equilibria/templates/manage/` (`specs/areas.toml`). The shared blocks it uses live under
`src/equilibria/blocks/` and belong to their own areas.

## Requirements

### Requirement: MANAGE Ghana one-year run from blocks
Source: change manage-template, ADR-0001, ADR-0011

`MANAGE` must build MANAGE-WB for `gha_gtap9` from blocks on Pyomo, and
`Exercise(MANAGE()).run()` must run the recipe `manage_one_year`: period
`2014` (`calibrate`, not solved) and period `2015` (`step`, solved with IPOPT),
with the active equation families and row instances of the GAMS 2015 solve
(9,452 rows).

### Requirement: Calibration read from the GAMS run, in solve units
Source: change manage-template, ADR-0008

The calibration must read MANAGE's calibrated parameters and 2014 levels from
the `GHA_BaU.gdx` of the reference run, converted to GAMS's solve units, and
must not read any 2015 level of a free cell. The Python model must work in
solve units.

### Requirement: A MANAGE base with wrong data does not load
Source: MAR-330, change manage-load-time-data-checks

`load_bau`, which every way of loading MANAGE goes through, must raise one `ValueError` that
names the file and what is wrong in it: when the GDX lacks a symbol the checks read; when the
SAM is empty, has a cell that is not a number or an account outside the set `is`; when a sale,
a purchase, a payment to a factor, an import or an export is negative; when the row and column
totals of an account differ by more than 0.01 % of the account; when a 2014 level is not a
number; and when a 2014 level differs from the flow of the SAM it was calibrated from by more
than one millionth.

- WHEN Ghana's baseline or one of its five shock runs is loaded THEN it passes.
- WHEN one cell of the SAM is 1 % off THEN the load fails and names its two accounts and the
  cell.
- WHEN the level of a purchase, a factor payment, an import, an income, saving or a debt is
  0.01 % off THEN the load fails and names it, with both numbers.
- WHEN an elasticity is infinite THEN it loads: it is GAMS's perfect substitution.
- WHEN output by good or an export is wrong THEN it loads: some goods are in physical units
  and are not compared.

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

### Requirement: MANAGE solves several years in a row
Source: MAR-267, change manage-years, `data/manage/gams/inc/solve/iterloop.inc`, `resLastYear.inc`

`recipe.manage_years(last)` must calibrate 2014 and solve every year from 2015 to `last`, each
from the year before it: the exogenous cells and the lags moved to the year, then the start point
of GAMS's `resLastYear.inc`, whose price factor needs the year before last from 2016 on.
`manage_one_year()` is `manage_years(2015)`. The years come from the data (`MANAGEData.years`, the
GDX's set `tt`), and the closure is the fixed cells of the last one: GAMS also fixes the stocks of
the years it already solved.

The birth and survival rates must take each year's own value. The average interest on the debt
(`e_avgDebtInt`) must weigh the debt issued in every past year.

- WHEN MANAGE runs to 2017 THEN every cell of each year matches the reference
  `reference("gha_gtap9_years", "gams", form="mcp", task="baseline", year=2030, mcp_solver="nlpec-ipopt")`
  at the tolerance of the one-year run, except `interest` in 2017, within 2e-5: GAMS's own row is
  loose there.
- WHEN `MANAGE_LAST_YEAR=2030` is set THEN the same test runs and compares every year to 2030.
- WHEN a recipe skips a year, or asks for a year the data do not have, THEN it is an error that
  names the year.

### Requirement: A policy over several years moves real GDP
Source: MAR-269, change manage-policy-years, `data/manage/gams/inc/model_def.inc`, `inc/cal/inical.inc`

The closure `simulation` is GAMS's task Simulation: `rgdpmp` free and `chixFacL`, the labour
productivity, fixed at the level the baseline found for each year (`MANAGEData.productivity`).
It must differ from the baseline closure in that pair only.

`shocks.policy_exercise(shock, start, last)` must solve the years before `start` as the baseline,
apply the shock in `start` and keep it in every later year.

- WHEN `vat_up` or `agri_labour` starts in 2016 THEN every cell of every year matches GAMS's run
  in `data/manage/gha_gtap9_policy_years` at the tolerance of the one-year run.
- WHEN there is no public borrowing THEN `interest` is not negative: its rows read the fourth power
  of the rate, so they hold at both signs. GAMS sets no bound and ends on the positive side.
- WHEN the shock is on a variable that takes the baseline's level every year (`chixFacL`,
  `brateU`, `drate`) THEN it is an error, since it would last one year.
- WHEN `start` is not between 2015 and `last` THEN it is an error.

### Requirement: MANAGE runs on JAX with the same numbers
Source: MAR-368, change manage-jax, change manage-jax-door, ADR-0011, ADR-0014

`MANAGE(backend="family")` must run every recipe of the template (one year, several years, the
shocks, a policy over several years) with no Pyomo model. The default backend stays Pyomo.

- WHEN a recipe is given no solver and no strategy THEN it uses those of the model's backend: the
  exercise is the same on both, but for `backend`.
- WHEN the model is built THEN its exogenous cells, and the cells no row reads, are the ones of
  the Pyomo route.
- WHEN a recorded GAMS run is repeated on JAX, also with `equilibria.manage.replicate(name,
  backend="family")`, THEN every cell matches at the tolerance of the Pyomo route.
- WHEN a year or a shock is solved THEN it is walked in steps from last year's solution
  (`continuation.Continuation`), and a step that does not converge, or where a quantity or a
  price changes sign, is taken again at half its length.
- WHEN no step length avoids it THEN the year's status says so; it is never `optimal`.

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

### Requirement: A result can be checked with shorter steps
Source: MAR-368, change manage-jax-door

The equations of a year can hold at more than one point, and a false one can have every sign
right. `equilibria.manage.check_steps(ex)` must solve a run exercise again with shorter steps and
return the cells that changed.

- WHEN both runs reach the same point THEN the table is empty.
- WHEN a cell changed THEN it is listed with both values and a WARNING is logged.
- WHEN there are no steps to shorten, or either run did not solve, THEN it raises; it never
  returns an empty table.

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

### Requirement: An emission target finds its tax
Source: MAR-269, change manage-ghg-target, `data/manage/gams/inc/shockFiles/redGhg.inc`, `inc/model.inc`

The closure `ghg_target(cut)` is the simulation closure with `emiGHG("GHGs")` fixed on upstream's
path (year number `n` of the run at `1 - cut * n / (years - 2)` of the baseline's level) and the
shifter `tEmiD0` of the emission tax free. `shocks.target_exercise(cut, last)` runs it.

- WHEN the cut is 0.10 THEN every cell of every year matches GAMS's run `ghg_target_10` in
  `data/manage/gha_gtap9_policy_years` at the tolerance of the one-year run, on Pyomo and on JAX,
  except `interest` in 2017, loose in GAMS's own row.
- WHEN the closure is compared with GAMS's THEN the same cells are held in every year.
- WHEN there is no target THEN the model has none of the tax's rows and variables of its own.
- WHEN the cut is not between 0 and 1, would take emissions to 0, the data have one solved year, or
  the emission rows are left out THEN it is an error.

### Requirement: Whole Newton steps are checked before they are kept
Source: MAR-269, change manage-ghg-target

On JAX a year is tried with whole Newton steps first. The point is kept only if it converged and no
quantity or price changed sign from last year.

- WHEN it is not kept THEN the trust region starts from the same start, as if nothing had run.

### Requirement: The door goes to the last year of the data
Source: MAR-368, change manage-door-years, ADR-0012

A run of several years must need `equilibria.manage` only: `load("gha_gtap9_years")`, which ships in
the wheel, `manage_years`, `policy_exercise` and `target_exercise`.

- WHEN a run has several years THEN `results(ex)` has a column per year, and `pct` is the change from
  2014 to the last one.
- WHEN a quantity or a price changes sign from any year to the next THEN `results` logs a WARNING that
  names both years.
- WHEN `results(policy).against(results(baseline))` is asked THEN it is the percent gap of each year;
  runs with other cells are an error.
- WHEN `replicate` runs `baseline_2030`, `vat_up_2016`, `agri_labour_2016` or `ghg_target_10` THEN
  every cell of every year is within the tolerance of the one-year run, except `interest` in 2017,
  loose in GAMS's own row.
- WHEN a shock given to `policy_exercise` reaches no cell, or names a variable the run does not have,
  THEN it is an error before anything is built.

### Requirement: GDP and population can be the user's
Source: MAR-405, change manage-own-projections, `data/manage/gams/inc/cal/inical.inc`

`project(data, gdp_growth, population_growth)` replaces the growth of the years it names, and works
out again everything GAMS derives from the two paths.

- WHEN GAMS runs on the same paths THEN every cell of every year to 2030 matches, in the baseline and
  in a policy on it, against `data/manage/gha_gtap9_projections`.
- WHEN a year or an age group is not named THEN it keeps its own growth rate.
- WHEN a policy or an emission target is asked on projected data THEN it needs `baseline=`, a run
  `manage_years` exercise on the same data that reaches the last year; without it, or with a baseline
  of other data, it is an error before anything is built.
- WHEN a year is not one the data solve, an age group does not exist, or a rate is not a number above
  -100 THEN it is an error that says which.

### Requirement: Depreciation can be the user's
Source: MAR-407, change manage-own-depreciation, `data/manage/gams/gtapSamV6.gms`, `inc/cal/inical.inc`

`project(data, depreciation=...)` takes a rate from the base year on, or rates by year and activity.

- WHEN it is one rate THEN the capital of 2014 is GTAP's depreciation over it, the returns of 2014
  follow, and the activities keep their proportions.
- WHEN it is by year THEN the capital of 2014 stays and a year not named keeps its own rate.
- WHEN GAMS runs with the same rates THEN every cell of every year to 2030 matches, against
  `data/manage/gha_gtap9_depreciation`.
- WHEN a shock moves `deprA` and the data have rates by year THEN it is an error: the shock would last
  one year only.

### Requirement: A policy starts from its baseline's solution
Source: MAR-407, change manage-own-depreciation

- WHEN `policy_exercise` or `target_exercise` has `baseline=` THEN every year before the shock
  starts from the baseline's solution of that year, so it is the baseline's.
- WHEN the VAT goes up on the baseline with 6 % of depreciation THEN every cell to 2030 matches GAMS
  (`data/manage/gha_gtap9_depreciation`).

### Requirement: Another country with the same code
Source: MAR-266, change manage-costa-rica

- WHEN `load("cri_gtap9")` is solved from 2015 to 2030 on the family backend THEN every cell matches
  GAMS (`data/manage/cri_gtap9`).
- WHEN a file or folder of another region is given THEN `load` takes its `<REGION>_BaU.gdx`.
- WHEN a folder has none, or several, THEN it is an error that says so.

### Requirement: A year across the borrowing kink is reached from the baseline
Source: MAR-266, change manage-costa-rica, `data/manage/gams/inc/model.inc` (`e_interest`)

- WHEN the walk from last year's solution does not reach a year of a policy with `baseline=` on the
  family backend THEN the walk starts from the baseline's solution of that year.
- WHEN Costa Rica's VAT goes up in 2016 THEN 2020, when the government borrows again, matches GAMS but
  for `totTr(w-ww_world)`, which no row reads.

### Requirement: The data of a country are made with no GAMS
Source: MAR-409, change build-country, `data/manage/gams/gtapSamV6.gms`, `inc/Base.inc`, `inc/cal`

- WHEN the calibration starts from the SAM of GAMS for Ghana or Costa Rica THEN every set, parameter,
  2014 level and fixed cell the model reads is GAMS's (`data/manage/gtap9_build`), with the gases
  converted in both.
- WHEN `build_country("COL")` starts from GTAP THEN GDP, prices, trade and debt are within 1e-4 of
  GAMS; what is left is the balancing of the SAM.
- WHEN the emissions of a gas other than carbon dioxide are read THEN they are converted from tonnes of the
  gas to CO2 equivalent (`WARMING`), and the national inventory is matched.
- WHEN the inventory of waste is shared out THEN the output of public services (`osg`) takes it, or water with
  `waste="wtr"`, as upstream; the comparisons with GAMS use `"wtr"`.
- WHEN the same country is asked for again THEN it is read from the cache; other options, data or code
  make it again.
- WHEN a region has no data on foreign debt THEN it has none, and Walras holds.
- WHEN a region has no population or demand parameters, or a download is not the expected file, THEN it is
  an error that says so.

### Requirement: A country made with no GAMS can have old and new capital
Source: MAR-434, change manage-build-two-capitals, `data/manage/gams/inc/Base.inc`, `inc/cal/inical.inc`

- WHEN `build_country(region, vintages=True)` is called THEN each capital has its elasticities and shares,
  and the calibration from GAMS's SAM of Colombia is GAMS's (`data/manage/col_gtap9_vintages`).
- WHEN Colombia is solved from that SAM to 2019 THEN every variable but the emissions is within 1e-4 of GAMS.
- WHEN `vintages` is left out THEN all capital moves, as before.

### Requirement: Capital can be old and new
Source: MAR-406, change manage-old-new-capital, `data/manage/gams/inc/model.inc` (`e_trentKaps` to
`e_xfacFpCap`), `inc/solve/iterloop.inc`

- WHEN the data come from a GAMS run with `vintages` on THEN last year's capital, less depreciation, stays
  in its activity, only the new capital moves, and an activity that shrinks leaves part of the old one
  idle at a lower rent.
- WHEN a year after the first is solved THEN the shares of the old tree are updated as GAMS does, so last
  year's new capital joins the old one.
- WHEN Ghana runs to 2030 THEN every cell matches `data/manage/gha_gtap9_vintages`, the baseline and the VAT
  policy, but `interest` in a year with almost no public borrowing, the foreign interest of 2029 and 2030 that
  reads it, and the new capital of `a-p_c` in 2020, within 3e-5: GAMS's own rows are loose there.
- WHEN the run has `updateOldVintage` off, `sectSpecInv` on, or an activity with no capital THEN it is an
  error that says so.
- WHEN the data have one capital THEN the model is the one it was.
