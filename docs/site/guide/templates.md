# Templates overview

A *template* is a complete, validated CGE model implementation: sets,
parameters, equations, calibration, and closure, ready to load a dataset
and solve. Status below is the parity status against the reference GAMS
implementation.

| Template | Model | Solve forms | Parity status |
|---|---|---|---|
| `equilibria.templates.gtap` | GTAP Standard 7 | MCP (PATH) · NLP (IPOPT), single- and multi-period | See the [GTAP 7 coverage matrix](gtap7_coverage_matrix.md) |
| `equilibria.templates.pep_pyomo` | PEP-1-1 v2.1 | NLP (IPOPT) · MCP (PATH) | 100% vs GAMS — see the [PEP coverage matrix](pep_coverage_matrix.md) |
| `equilibria.templates.simple_open` | Hosoe's standard CGE (gamslib `stdcge`) | square system (IPOPT, PATH or Newton) | 100% vs GAMS at base, check and tariff shock |
| `equilibria.templates.manage` | MANAGE-WB, Ghana, 2014 to 2030 (GTAP 9) | NLP (IPOPT, Pyomo) or JAX | 100% vs GAMS: 9,452 rows a year; 5 shocks of 2015, and 4 runs to 2030 |
| `equilibria.templates.horridge_simple` | Horridge and Pearson's SIMPLE (GEMPACK TABLO) | square system (IPOPT, Pyomo), levels | 27 of 27 GEMSIM runs: every cell within 1e-4 points and 1e-6 relative, updated values within 2e-6 |
| `equilibria.templates.gtap6` | Purdue's GTAP 6.2 (GEMPACK TABLO) | square system (sparse Newton with MUMPS, Pyomo), levels, the shock in step periods | 20 of 20 recorded runs on GTAP 10A (3x3 and 10x7 in CI, recorded with RunGTAP's GTAP 6.2 program; `gtap6_20x41` is data only): every percent cell within 1e-4 points, updated values within 1e-5, one 10x7 cell held to a finer run; see the [GTAP 6.2 parity matrix](gtap6_parity_matrix.md) |
| `equilibria.templates.gtapcour` | RunGTAP's GTAPCOUR: GTAP 6.1 with Cournot oligopoly (GEMPACK TABLO) | square system (sparse Newton, Pyomo or JAX), levels, the shock in step periods | 17 of 17 GEMPACK runs on 28x3, and 6 of 6 on each of 3x3 (RORDELTA = 0) and 10x10 built from public RunGTAP data, and 2 consecutive-period chains on 10x10: every percent cell within 1e-5 of its level, updated values within 1e-5; on JAX with no exception (one documented Pyomo exception on 28x3); see the [GTAPCOUR parity matrix](gtapcour_parity_matrix.md) |
| `equilibria.templates` (legacy PEP) | PEP-1-1 (cyipopt) | NLP | Superseded by `pep_pyomo`; to be removed |

## GTAP Standard 7 (`gtap`)

The flagship template, built from blocks (see {doc}`architecture`): GTAP
Standard 7 with the altertax variant,
single-period and multi-period (base → check → shock), both `ifSUB` modes,
solved as MCP (PATH) or NLP (IPOPT) across 6 datasets (3×3 … 20×41).
Start with the {doc}`GTAP quickstart <gtap_quickstart>`; welfare analysis
in {doc}`welfare_decomposition`.

## MANAGE-WB (`manage`)

The World Bank's MANAGE model for Ghana (GTAP 9 data): 2014 is the
calibrated base, and each year to 2030 is solved from the last. It is built from the blocks of
`equilibria.blocks` plus thirteen model-specific ones: a seven-level production
tree, a make matrix, Armington and CET trade in share-and-dual-price form, a CDE
household and the government, funds, capital, factor-market, macro, demography and
emissions groups. The 9,452 rows and columns, and five shocks (`tariff_half`,
`vat_up`, `oil_price`, `agri_labour` and `gov_spending`), match the GAMS run
in every cell (`equilibria.compare` with the `manage` map, references in
`data/manage/`). The calibration is GAMS's own, read from its GDX: porting it is a
later change.

<!-- fragmento -->
```python
from equilibria.manage import Exercise, MANAGE, load, manage_one_year, replicate, results

data = load("gha_gtap9")
ex = Exercise(MANAGE(dataset=data), manage_one_year())
ex.run()                                # 2014 calibrated, 2015 solved
results(ex)                             # macro summary; .tables[var] for every variable

replicate("vat_up").over_tolerance()    # [] = replicates GAMS
```

With `load("gha_gtap9_years")` it goes on to 2030: `manage_years` is the baseline,
`policy_exercise` a shock that stays, with real GDP free, and `target_exercise` an emission target.
`project` puts your own path of GDP and population in the place of the one in the data.
`results(policy).against(results(baseline))` gives the effect year by year.
`load("gha_gtap9_vintages")` is the same with old and new capital: last year's stays in its activity.

Your own shock, the closure that holds what it fixes, and the steps: the
{doc}`MANAGE quickstart <manage_quickstart>`. Every recorded run against GAMS:
{doc}`manage_parity_matrix`.

MANAGE runs on Pyomo and IPOPT by default. `MANAGE(backend="family")` runs the same
recipes on JAX, with the same numbers and no Pyomo model: a run to 2030 takes 78 s
against 183 s (measured on one Mac). On Pyomo two shocks, `tariff_half` and `oil_price`, need three IPOPT
steps (the shock applied in thirds) because one solve from the baseline does not
converge or reaches a negative root; GAMS reaches the same point in one solve
because it divides each row by its lagged level (its row scaling). On JAX every year
and every shock is walked in steps. `equilibria.manage.check_steps(ex)` solves a run again with
shorter steps and lists what changed: the equations can hold at more than one point.

## PEP-1-1 v2.1 (`pep_pyomo`)

The PEP-1-1 v2.1 single-country CGE ported from GAMS to Pyomo — six
modules (`pep_pyomo_sets`, `pep_pyomo_parameters`, `pep_pyomo_equations`,
`pep_pyomo_blocks`, `pep_pyomo_scenarios`, `pep_pyomo_solver`). Both the
NLP form (vs GAMS CNS) and the MCP form (vs GAMS-native MCP) reproduce the
GAMS reference at 100% cell parity, including the SIM1 export-tax
counterfactual. Start with the {doc}`PEP quickstart <pep_quickstart>`.

The original cyipopt-based PEP template (`pep_*` modules under
`equilibria.templates`, the engine `PepSimulator` runs) is superseded by
`pep_pyomo` and is scheduled for removal. Its calibrator,
`PEPModelCalibrator`, is shared: `pep_pyomo` calibrates with it.

## simple_open (`simple_open`)

The standard CGE model of Hosoe, Gasawa and Hashimoto (chapter 6 of their
handbook), shipped with GAMS as `stdcge`: Cobb-Douglas value added, fixed
intermediates, CET exports, Armington imports with tariffs, one household,
a government and investment. It is built from the generic level-form blocks
(`blocks/production`, `trade`, `demand`, `institutions`, `equilibrium`) and
reads its goods and factors from the SAM, so any SAM with the same accounts
works; the book's SAM (bread and milk) is the default.

It is the first template that runs on the core driver (ADR-0011): one model
with the periods `base`, `check` and `shock`, flown by its default recipe.

```python
from equilibria.core import Exercise
from equilibria.templates import SimpleOpenEconomy

ex = Exercise(SimpleOpenEconomy(), shock={"tau_m": 0.0})  # abolish every tariff
results = ex.run()  # {period: {"code", "residual"}}
ex.model.value("M", ("BRD",), "shock")  # one cell of one period
```

The shock gives new levels of instruments: the tax rates `tau_d`, `tau_z` and
`tau_m` are fixed variables, changed only in the shock period. The three periods
match GAMS in every cell (`equilibria.compare` with the `stdcge` map, reference
in `data/stdcge/`). Example: `examples/cge/example_07_templates.py`.

(sam-simple-open)=
### The SAM of simple_open

The file is a square table with ten accounts (`data/stdcge/hosoe_2x2/sam.csv`). The row receives and the column pays, in percent of GDP ({doc}`sam_accounts` explains how
to read it and compares it with the other models).

```{raw} html
:file: ../../assets/sam/simple_open.svg
```

Each arrow follows the money, and its number is the flow in percent of GDP. A faded box is an
account this model does not have. The drawing leaves out transfers, interest, stocks
and margins; the table below has every flow.

<!-- sam:simple_open -->

| receives ↓ pays → | ACT | COM | FAC | HHD | GOV | TAX | INV | ROW | Total |
|---|---|---|---|---|---|---|---|---|---|
| **ACT** activities: `BRD`, `MLK` |  | 151.0 |  |  |  |  |  |  | 151.0 |
| **COM** commodities: `BRD`, `MLK` | 53.9 |  |  | 49.0 | 32.4 |  | 30.4 | 11.8 | 177.5 |
| **FAC** factors: `CAP`, `LAB` | 88.2 |  |  |  |  |  |  |  | 88.2 |
| **HHD** households: `HOH` |  |  | 88.2 |  |  |  |  |  | 88.2 |
| **GOV** government: `GOV` |  |  |  |  |  | 34.3 |  |  | 34.3 |
| **TAX** taxes: `IDT`, `TRF` | 8.8 | 2.9 |  | 22.5 |  |  |  |  | 34.3 |
| **INV** saving and investment: `INV` |  |  |  | 16.7 | 2.0 |  |  | 11.8 | 30.4 |
| **ROW** rest of the world: `EXT` |  | 23.5 |  |  |  |  |  |  | 23.5 |
| **Total** | 151.0 | 177.5 | 88.2 | 88.2 | 34.3 | 34.3 | 30.4 | 23.5 |  |

<!-- /sam -->

- **One account per good.** In the file bread (`BRD`) is both the sector that bakes it and the
  good that is sold. The table splits it in two, ACT and COM.
- **Two taxes have an account**, `IDT` on production and `TRF` on imports. The income tax is
  the cell that `HOH` pays `GOV`; the table puts it in TAX.
- **Goods and factors are not named in the code.** The factors are the accounts that pay
  the household, and the goods are the rest.

`load_sam` stops if the rows and the columns have other labels, if one of the six named accounts
(`IDT`, `TRF`, `HOH`, `GOV`, `INV`, `EXT`) is missing, or if an account does not balance. It
does not look at signs. `equilibria doctor simple_open DATA` then solves the model on the data
and checks the calibration, a tariff shock, Walras' law and homogeneity.

## SIMPLE (`horridge_simple`)

Horridge and Pearson's SIMPLE, a GEMPACK teaching model written as 20
linearised TABLO equations (`data/horridge_simple/simple.tab`), ported to levels:
every base price is 1, so the calibration is the HAR's value shares. Eight of the
equations are one `CESTree` (Leontief industries, Cobb-Douglas final users, a CES
per good and user over domestic and imported sources); the rest are six small
model-specific blocks. The closure and the shock of a run come from its GEMSIM
command file (`run.cmf`): `exogenous` lines and `swap` lines give the fixed cells,
`shock` lines the GEMPACK percentages. The datasets are `horridge_simple` (5
sectors), `horridge_simple_d050` and `horridge_simple_d100`.

<!-- fragmento -->
```python
from equilibria.templates.horridge_simple.template import run_exercise
from equilibria.templates.horridge_simple.parity import compare_run

ex = run_exercise("horridge_simple", "prod_fixcap")  # closure and shock from run.cmf
ex.model.value("XT", ("out", "srv"), "shock")       # z("srv") in levels
gaps = compare_run(ex.model, "horridge_simple", "prod_fixcap")  # against GEMSIM
```

Each run is compared cell by cell with GEMSIM's `sl4dump.har` (percent changes
rebuilt as levels on the template's own `check` period) and `updated.har` (the
updated values), at 1e-4 percentage points and 1e-6 relative (updated values:
2e-6). Cells with no data (the TABLO's ID01 guards) are not compared. `xgdp` has no levels equation: it is a
Divisia index, computed after the shock's solve as a Tornqvist chain over 32
solves along the shock. An independent emulator of the linearised TABLO
(`scripts/horridge_simple/tablo_emulator.py`, GEMSIM's Gragg method) agrees with
the template to 1e-9 points from the same data (d050 with Gragg 8-16-32 steps).
The updated values get 2e-6 because GEMSIM's own are up to 1.14e-6 off the exact
TABLO solution in three runs (the emulator's evidence), where the template's are
within 6.8e-8. The measured gaps are in
`specs/templates/horridge_simple/changes/archive/2026-12-01-simple-levels-template/measurement.md`.
SIMPLE has no public door yet (ADR-0012): it has no closure class.

(sam-simple)=
### The SAM of SIMPLE

SIMPLE reads half a SAM: what is made and who buys it. The row receives and the column pays, in percent of GDP ({doc}`sam_accounts` explains how
to read it and compares it with the other models).

```{raw} html
:file: ../../assets/sam/horridge_simple.svg
```

Each arrow follows the money, and its number is the flow in percent of GDP. A faded box is an
account this model does not have. The drawing leaves out transfers, interest, stocks
and margins; the table below has every flow.

<!-- sam:horridge_simple -->

| receives ↓ pays → | ACT | COM | FAC | HHD | GOV | INV | ROW | Total |
|---|---|---|---|---|---|---|---|---|
| **ACT** activities: `IND` |  | 160.8 |  |  |  |  |  | 160.8 |
| **COM** commodities: `COM` | 60.8 |  |  | 37.4 | 16.5 | 48.0 | 41.9 | 204.6 |
| **FAC** factors: `Capital`, `Labor` | 100.0 |  |  |  |  |  |  | 100.0 |
| **HHD** households: `Hou` |  |  |  |  |  |  |  |  |
| **GOV** government: `Gov` |  |  |  |  |  |  |  |  |
| **INV** saving and investment: `Inv` |  |  |  |  |  |  |  |  |
| **ROW** rest of the world: `Exp`, `imp` |  | 43.8 |  |  |  |  |  | 43.8 |
| **Total** | 160.8 | 204.6 |  | 37.4 | 16.5 | 48.0 | 41.9 |  |

<!-- /sam -->

- **Nobody receives the income of the factors**, so the rows of households, government and
  investment are empty and only ACT and COM balance. GDP is the payment to factors.
- **There are no taxes in the data.** A tariff comes in as a shock to the price of imports.
- **The header `USE` has three dimensions**: good, source (`dom`, `imp`) and user. The users
  are the five sectors, `Hou`, `Gov`, `Inv` and `Exp`. `FACT` has the factors, and `SIG` the
  elasticities.

`load_simple` stops if the sectors, sources, factors or users are not the ones of the model, if
a value is negative or not a number, or if the costs and the sales of a sector differ by 0.001
or more, which is the check of `simple.tab`. `equilibria doctor horridge_simple` solves the model
and checks it: the calibration, a rise in the price of imports, that GDP by expenditure
equals GDP by income, and homogeneity.

## GTAP 6.2 (`gtap6`)

Purdue's GTAP 6.2 (`data/gtap6/gempack_purdue62/gtap.tab`, 210 linearised TABLO
equations), ported to levels: every base price is 1, the trees (production,
Armington, bilateral imports, government, margins) are `CESTree`s over
flattened compound sets, the household is `CDEDemand`, and the regional
household, the global bank, the trade margins and the price wedges are
model-specific blocks. The closure (std, or unemp with a fixed real wage in
EU_28) and the shock come from each run's command file. The datasets with
recorded runs are `gtap6_3x3` and `gtap6_10x7` (5 shocks x 2 closures each),
recorded on GTAP 10A with RunGTAP's GTAP 6.2 program (CORRSENS `gtap.exe`,
`data/gtap6_rungtap`; the tool name is still `gemsim`). `gtap6_20x41` is data
only: RunGTAP without a GEMPACK licence cannot solve it (MAR-358).

Use it through its door, `equilibria.gtap6` (step by step in the
{doc}`GTAP 6.2 quickstart <gtap6_quickstart>`):

<!-- fragmento -->
```python
from equilibria.gtap6 import ClosureConfig, Exercise, GTAP6, gtap6_path, load, replicate, results, shock

data, closure = load("gtap6_3x3"), ClosureConfig.std()
ex = Exercise(
    GTAP6(dataset=data, closure=closure),
    gtap6_path(),
    shock=shock({"tms": {("Food", "EU_28", "ROW"): -10.0}}, data, closure),
)
ex.run()
results(ex)                                          # GEMSIM's names; Richardson by default
replicate("gtap6_3x3", "tariff_std").over_tolerance()  # [] when every cell matches GEMSIM
```

Three of GTAP's rows are Divisia indices with no levels form (the numeraire
`pfactwld`, `ppriv` inside the unemp real wage, `psave`): the shock is walked
in K step periods, each of those rows a Tornqvist increment from the previous
period, and two paths (K = 2 and 4) are combined by Richardson extrapolation.
The Divisia report indices and the welfare decomposition are post-steps over
the same path. Each run is compared cell by cell with GEMSIM's `sl4dump.har`
(all 234 variables) and `updated.har`: every percent and Divisia cell within
1e-4 points, every updated value within 1e-5 relative (the HAR is float32).
VIWS is compared against VXWD + margins, because a HAR may break that identity
(the GTAP 10A `gtap6_20x41` does, in 4 cells by more than 1e-5; 3x3 and 10x7 do
not). The EV and its decomposition (`EV`, `EV_ALT`, `CNT*`) must be within 1e-7 of
the region's income; the other `(change)` variables are compared but have no bound yet. A 20x41 run is past the 3-minute Pyomo cap (ADR-0014).
`GTAP6(backend="family")` runs the same recipes as JAX arrays with no Pyomo
model: on 3x3 and 10x7 it matches Pyomo within 1e-9 in every cell. On the GTAP 11
data its 10 `gtap6_20x41` runs passed the GEMSIM bounds
(`specs/templates/gtap6/changes/archive/2026-12-04-gtap6-jax/`); on
GTAP 10A 20x41 has no recorded run to compare with.
The measurement and the evidence are in
`specs/templates/gtap6/changes/archive/2026-12-03-gtap6-levels-template/measurement.md`.
The run-by-run evidence is the {doc}`GTAP 6.2 parity matrix <gtap6_parity_matrix>`.

## GTAPCOUR (`gtapcour`)

RunGTAP 3.75's GTAPCOUR (`data/gtapcour/gempack_rungtap375_irtsprof/gtapcour.tab`):
GTAP 6.1 with a Cournot oligopoly, increasing returns to scale and free or
fixed entry, used on a 28x3 Morocco-EU dataset (`gtapcour_28x3`). It runs on
gtap6's blocks: gtap6's stack with its price wedges replaced (`@overwrite`) on
the oligopoly cells, plus the shared `Cournot` block
(`equilibria.blocks.competition`), the perceived demand elasticity and the
tax ratio. The six closures and the shocks of the 17 recorded runs come from
each run's Command file.

Use it through its door, `equilibria.gtapcour` (step by step in the
{doc}`GTAPCOUR quickstart <gtapcour_quickstart>`):

<!-- fragmento -->
```python
from equilibria.gtapcour import ClosureConfig, Exercise, GTAPCOUR, gtapcour_path, load, replicate, results, shock

data, closure = load("gtapcour_28x3"), ClosureConfig.enfenr()
ex = Exercise(
    GTAPCOUR(dataset=data, closure=closure),
    gtapcour_path(),
    shock=shock({"tms": {("txt", "EU", "MOR"): -50.0}}, data, closure),
)
ex.run()
results(ex)                                                # GEMPACK's names; Richardson by default
replicate("gtapcour_28x3", "endow_enfenr").over_tolerance()  # [] when every cell matches GEMPACK
```

The shock is walked as in gtap6, with one difference: it moves by equal
amounts of its level per step, as GEMSIM moves it, so the sums along the path
(the Divisia reports, the welfare decomposition) match GEMSIM's. Each run is
compared with all 252 variables of the reference `sl4dump.har` and with
`updated.har`. A percent or Divisia cell is judged as a level: within 1e-5 of
`1 + x/100`, or within 1e-4 points below -90 % (cells move by up to +3714 %,
where 1e-4 points is below the float32 figures of the reference). Updated
values must be within 1e-5 relative. The five FTA runs compare against
RunGTAP's own program at Gragg 40-80-120, because at 20-40-60 GEMPACK's own step error is
5.4e-3 points on qxs(sgp,EU,MOR). One cell, qiw(sgp,MOR) in those five
runs, is held to 1.5e-3 points on Pyomo: it is our step error at 8/16 steps.
The EV and its decomposition must be within 1e-6 of the region's income; the other
`(change)` variables are compared with no bound. A run
takes 0.9 minutes on Pyomo (1.9 for the FTA runs). The measurement and the
evidence are in
`specs/templates/gtapcour/changes/archive/2026-12-05-gtapcour-levels-template/measurement.md`.
`GTAPCOUR(backend="family")` runs the same recipes as JAX arrays with no
Pyomo model: it matches Pyomo within 1e-9 in every cell
(`specs/templates/gtapcour/changes/archive/2026-12-06-gtapcour-jax/`). There a
run walks its shock once, as a Hermite path of 8 nodes
(`parity.hermite_run`): each node starts from the nodes before it, the
derivatives along the path come from the nodes, and the Divisia levels and
the reports are integrated on the path filled between them. Every run passes
with no exception, `qiw(sgp,MOR)` included (three in CI, the rest `slow`).
A 28x3 run takes 0.08 to 0.23 minutes
(`specs/templates/gtapcour/changes/archive/2026-12-08-gtapcour-hermite-path/`).
The run-by-run evidence is the {doc}`GTAPCOUR parity matrix <gtapcour_parity_matrix>`.

Two shocks can run one after the other, as RunGTAP chains a run on another
run's updated data. `gtapcour.periods.next_database` writes the database a
run left: gtap6's 24 updated value headers (`gtap6.updated`) plus `CVR` and
`SCAL`, which GTAPCOUR updates with the oligopoly. `chain_run` then runs the
second Command file on that database, calibrated again, as GEMPACK does. On
`gtapcour_10x10` the FTA followed by +2 % productivity in China matches
RunGTAP's gtapcour.exe chain in every cell, in the enfenr and nefenr closures
(`specs/templates/gtapcour/changes/archive/2026-12-13-gtapcour-consecutive-periods/`).
