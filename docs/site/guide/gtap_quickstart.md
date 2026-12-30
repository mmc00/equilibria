# GTAP: from zero to a tariff shock

The GTAP template implements the GTAP Standard 7 specification. You build
the model from its blocks (see {doc}`architecture`), write a shock on it, and
solve `base → check → shock` in one multi-period model, as the GAMS
`loop(tsim)` does.

This guide covers:

1. Inspecting a GTAP dataset.
2. Building the model and running a tariff shock.
3. Reading the welfare effect.
4. Reading the results in GEMPACK's names.
5. Checking the result against GAMS.
6. Replicating a recorded GEMSIM run.

## Prerequisites

```bash
pip install -e ".[pyomo,ipopt,excel]"
```

The model is solved as an MCP with PATH through its C API. equilibria finds
the `path-capi-python` checkout and the PATH libraries as described in
{doc}`path_capi`.

Everything this guide uses comes from one place, the GTAP door
`equilibria.gtap` (`load`, `GTAP`, `ClosureConfig`, `gtap_static`, `Exercise`,
`results`, ...). Each name is the same object as in its own module, so nothing
is hidden: you still build every piece and see it.

`equilibria` ships two GTAP datasets as native HAR/PRM files inside the
wheel, loaded with `load(...)`:

- `"9x10"`: the canonical GAMS Standard 7 aggregation, 10 regions × 10
  commodities.
- `"nus333"`: the Burfisher NUS333 database (GTAPv7/GEMPACK), 2 regions
  (`USA`, `ROW`) × 3 commodities.

`load` also takes the name of a dataset in the repository's `data/` folder
(in a checkout) or the path of any folder with `basedata.har`, `sets.har` and
`default.prm` (and `baserate.har` if it has one): your own aggregation loads
the same way (Step 5 loads one from `data/`). `load(source, prm="3x3ces.prm")`
picks another elasticities file of the folder.

`load` checks the data before it uses them. It stops with an error that names the
account, the cell and the gap when:

- costs and sales of an activity, supply and uses of a commodity, imports and their
  uses, cif and fob values, transport margins, world saving and investment, or the
  income and spending of a region differ by more than 0.01 % (and 1,000 dollars);
- a set, a flow or an elasticity the model needs is missing;
- a value is not a number, or is negative where it cannot be;
- the regions, sectors or factors of a file are not those of `sets.har`, in the same
  order.

It cannot see a flow that is wrong only before or after tax: the data still balance, at
another tax rate.

A detailed aggregation can have activities that sell a few thousand dollars, and they can
stop the solver. `load(source, drop_below=0.1)` leaves out those that sell less than 0.1
million dollars. The other flows then move a little, so that all the accounts above hold
again; tax rates do not move. A warning lists what was dropped. Imports that competed with a
dropped producer can give another result, so say in your work that you used it.

## Step 1: Inspect the dataset

```python
from equilibria.gtap import load

params = load("nus333")  # or "9x10"
sets = params.sets

print("Regions:    ", sets.r)
print("Commodities:", sets.i)
print("Activities: ", sets.a)
print("Factors:    ", sets.f)
# Regions:     ['USA', 'ROW']
# Commodities: ['AGR', 'MFG', 'SER']
# Activities:  ['AGR', 'MFG', 'SER']
# Factors:     ['LAND', 'LABOR', 'CAPITAL']
```

`load` reads `basedata.har`, `sets.har`, `default.prm` and, when the
dataset has one, `baserate.har`, and returns a calibrated `GTAPParameters`.

(sam-gtap7)=
## The SAM behind it

GTAP does not come as a SAM. `basedata.har` holds flows, most of them at two prices. But the
flows of one region do make a SAM. This is the one of the United States in `nus333`. The row receives and the column pays, in percent of GDP ({doc}`sam_accounts` explains how
to read it and compares it with the other models).

```{raw} html
:file: ../../assets/sam/gtap7.svg
```

Each arrow follows the money, and its number is the flow in percent of GDP. A faded box is an
account this model does not have. The drawing leaves out transfers, interest, stocks
and margins; the table below has every flow.

<!-- sam:gtap7 -->

| receives ↓ pays → | ACT | COM | FAC | REG | HHD | GOV | TAX | INV | ROW | Total |
|---|---|---|---|---|---|---|---|---|---|---|
| **ACT** activities: `ACTS` |  | 175.0 |  |  |  |  |  |  |  | 175.0 |
| **COM** commodities: `COMM` | 81.7 |  |  |  | 70.8 | 16.1 |  | 19.1 | 9.9 | 197.5 |
| **FAC** factors: `ENDW` | 83.8 |  |  |  |  |  |  |  |  | 83.8 |
| **REG** regional household: `REG` |  |  | 60.4 |  |  |  | 30.7 |  |  | 91.0 |
| **HHD** households: `VDPP`, `VMPP` |  |  |  | 70.8 |  |  |  |  |  | 70.8 |
| **GOV** government: `VDGP`, `VMGP` |  |  |  | 16.1 |  |  |  |  |  | 16.1 |
| **TAX** taxes: two prices of a flow | 9.5 | 6.6 | 14.5 |  |  |  |  |  |  | 30.7 |
| **INV** saving and investment: `VDIP`, `VMIP`, `SAVE`, `VDEP` |  |  | 9.0 | 4.2 |  |  |  |  | 5.9 | 19.1 |
| **ROW** rest of the world: the other regions |  | 15.8 |  |  |  |  |  |  |  | 15.8 |
| **Total** | 175.0 | 197.5 | 83.8 | 91.0 | 70.8 | 16.1 | 30.7 | 19.1 | 15.8 |  |

<!-- /sam -->

What to look at:

- **All the income goes to the regional household (REG).** It receives what factors earn and
  every tax, and divides it among private spending, public spending and saving. So there are
  no transfers and no enterprises.
- **A tax is the difference between two prices.** A header that ends in `P` is at purchasers'
  prices, and one in `B` at basic prices.
- **The rest of the world is the other regions.** Imports are valued cif and exports fob, plus
  the transport services the region sells to the world (`VST`).
- **Foreign saving is not in the file.** It is imports less exports, and it makes saving equal
  to investment.

Where each cell comes from:

| Cell (row, column) | Headers of `basedata.har` |
|---|---|
| ACT, COM | `MAKS` |
| COM, ACT | `VDFP + VMFP` |
| FAC, ACT | `EVFB` |
| TAX, ACT | `EVFP - EVFB` |
| TAX, COM | output `MAKB - MAKS`; uses `(VDFP + VMFP + VDPP + VMPP + VDGP + VMGP + VDIP + VMIP)` less the same in `B`; exports `VFOB - VXSB`; imports `VMSB - VCIF` |
| TAX, FAC | `EVFB - EVOS` |
| REG, FAC | `EVOS - VDEP` |
| COM, HHD and HHD, REG | `VDPP + VMPP` |
| COM, GOV and GOV, REG | `VDGP + VMGP` |
| COM, INV | `VDIP + VMIP` |
| INV, REG and INV, FAC | `SAVE`; `VDEP` |
| ROW, COM and COM, ROW | `VCIF`; `VFOB + VST` |

That each account balances is what `load` checks, cell by cell (the list is in
Prerequisites). `equilibria doctor gtap DATA` checks the model on those data (Step 2).

## Step 2: Build the model and run a tariff shock

An `Exercise` puts three pieces together: the template (`GTAP`: the data, the
closure, the residual region), the recipe (`gtap_static`: which periods to solve
and how) and the shock. `run()` builds the multi-period model from the GTAP
blocks and solves it. The shock lives in the `ShockBlock`: every policy or
technology instrument (`imptx`, `lambdava`, `aft`, ...) is a fixed variable per
period, and a shock is its `shock`-period cell differing from the `check` one.

```python
from pyomo.environ import value

from equilibria.gtap import GTAP, ClosureConfig, Exercise, gtap_static

# The RunGTAP default closure: free trade balance, investment by the rate of
# return (savf_flag="capFlex"). Pass only what changes,
# e.g. ClosureConfig.gtap_default(savf_flag="capFix") for a fixed trade balance.
closure = ClosureConfig.gtap_default()
# +10% on the tariff power (1 + tms) of one route, as in a GEMPACK .EXP:
route = ("USA", "MFG", "ROW")  # (exporter, commodity, importer)

# GAMS compStat does not solve the base: its levels are the benchmark.
ex = Exercise(
    GTAP(params, closure, residual_region="ROW"),  # "ROW": the residual region
    gtap_static("gtap", solve_check=True),
    shock={"imptx": {route: 10.0}},
)
codes = ex.run()  # {period: {"code", "residual"}}
m = ex.model.pyomo  # the solved Pyomo model
print(codes["shock"])  # {'code': 'optimal', 'residual': ...}
for t in ("check", "shock"):
    print(t, value(m.xw[(*route, t)]))
# check 0.9668...
# shock 0.7155...
```

`check` must replicate `base`: it is the benchmark solved again, and a
`check` that moves means the model does not reproduce its own data. `shock`
is the counterfactual.

A code `"optimal"` says the solver converged and Walras' law holds at the point it
left. A solver can stop at a wrong point and still report success, so after each solve
the run measures the Walras gap; above 1e-5 of the residual region's income the code
says so instead (`"walras 8.1e-03, should be 0; worst row ..."`) and `results(ex)`
refuses the run. The levels stay on `ex.model`. A Johansen shock is not checked: one
linear step does not satisfy the levels equations. To list what was measured in every
period, with what to do about it:

```python
from equilibria.doctor import diagnose

diagnose(ex)  # solver, Walras, unmet equations and prices on their floor
```

To check the model on your own data before trusting a result, run `equilibria doctor
gtap DATA`, with a bundled base (`nus333`) or a folder that holds `basedata.har`,
`sets.har` and `default.prm`. It needs the JAX backend ({doc}`jax_backend`) and no
other program. It solves two shocks and looks at four things:

| Check | What must be true | If it fails |
|---|---|---|
| calibration | the data are an equilibrium before any solve, and solving moves nothing | the data do not balance; it names the equation |
| solution | every equation holds after raising all tariffs 10 % | try the shock in steps |
| walras | the market the system leaves out clears too | do not use the results |
| homogeneity | raising the numeraire 10 % raises every price and value 10 % and moves no quantity | an equation holds a fixed amount of money; it names the variable |

The command exits with 1 if one fails. `equilibria.doctor.check_model("gtap", data,
closure)` returns the same list, on your closure. The other models have it too:
`equilibria doctor gtap6`, `gtapcour`, `simple_open`, `horridge_simple` and `manage`
(dynamic: only the solution and Walras). Installed with `pip`, `simple_open` needs a
folder with your `sam.csv` and `closure.yaml`, and `horridge_simple` does not run: its
data are only in a checkout of the repository. The four say a model agrees with its data and
with itself; that its equations are the published ones is what the comparisons with
GEMPACK and GAMS show.

Calibration does not see a wrong tax. GTAP stores most flows twice, before and after
tax, so a wrong number in one of the two still balances: it only changes the tax rate.

To see how well the
equations hold, `summary` prints a panel for the period: the code, Walras, the
largest, mean and median residual, and the equations with the largest
residuals. It also warns when a variable rests on its floor: prices carry a
small lower bound only to keep the solver away from zero, so an `"optimal"`
solve with a price there is a corner the model does not mean (`s.on_floor` lists them). It
returns the same numbers.

```python
from equilibria.gtap import summary

s = summary(m, codes, period="shock")
print(s.max_residual < 1e-6)  # True
s.worst[0].equation  # the equation with the largest residual
```

`summary` works on the period that was solved last: once the exercise moves on
to the next period it deactivates the previous one's equations, and `summary`
refuses an inactive period rather than report another one under its name.

The shock, `{instrument: {cell: pct}}`, takes each number as the GEMPACK
percentage change; the exercise writes it with `apply_shock`, which converts it
to levels according to the instrument (`shocks.GEMPACK_KIND`), starting from the
`check` value:

| Kind | Instruments | Level in the shock period |
|------|-------------|---------------------------|
| `pct` | `lambdava`, `aft`, `pop`, `lambdaf`, `axp`, `lambdam`, `lambdamg`, `pnum` | `x * (1 + p/100)` |
| `power` | `imptx`, `exptx`, `prdtx_rai`, `dintx_tgt`, `mintx_tgt` | `(1 + t) * (1 + p/100) - 1` |
| `power_kappa` | `kappaf` | `1 - (1 - k) / (1 + p/100)` |
| `power_fct` | `fcttx` | `fcttx` absorbs the change of `1 + fctts + fcttx` |

Several instruments and cells go in one shock. A cell no live equation reads, a misspelt label or an
out-of-domain value raises `ValueError` before any solve. With `if_sub=True`
an `imptx` cell is read by `eq_xweq` (the tariff enters through the inlined
import price), so it takes a shock as with `if_sub=False`.

Without a shock, the exercise writes the reference GAMS run's default in the
`ShockBlock` (`shocks.apply_default_tariff`): in `mode="gtap"`,
+10% on the power of every import tariff, the domestic diagonal included; in
`mode="altertax"`, every tariff rate times 1.1. It is a shock like any other:
the equations are not rebuilt.

To shock every cell of an instrument at one size, as GEMPACK's
`Shock tm = uniform 3`, write `uniform(pct)` in place of the cells:
`shock={"imptx": uniform(3)}` (`from equilibria.templates.gtap import uniform`).
It takes every `shock` cell of the instrument that a live equation reads, the
cells the default tariff takes, so in `mode="gtap"` `uniform(10)` on `imptx` is
that default. It is a percentage: `apply_shock(..., levels=True)` refuses it.

The same shock can be written in GEMPACK's names. `shock` translates it
(`tms(i,s,d)` is `imptx(s,i,d)`, `to` is `prdtx_rai`, `qe` is `aft`...) and checks
it before any build: an unknown variable, a label outside its set (any case is
fine) or a cell the closure leaves free raises `ValueError` and names it. A
variable over fewer sets than its instrument (`tm(i,d)`, `atd(d)`) reaches every
route of the data with a flow.

```python
from equilibria.gtap import rate_cut, shock

print(shock({"tms": {("MFG", "USA", "ROW"): 10.0}}, params, closure))
# {'imptx': {('USA', 'MFG', 'ROW'): 10.0}}
```

RunGTAP's `Shock tms = rate% X` changes the tariff RATE by X %; `rate_cut` writes
it out as the `tms` cells of the power, `100 [(1 + (1 + X/100) t) / (1 + t) - 1]`
with `t = VMSB/VCIF - 1`, on the `(exporter, importer)` pairs you give. Routes
with no trade or no tariff are left out:

```python
print(rate_cut(params, [("ROW", "USA")], -30.0))  # cut ROW's tariffs into USA 30 %
# {('AGR', 'ROW', 'USA'): -0.4618..., ('MFG', 'ROW', 'USA'): -0.3644...}
```

Pass it as `shock({"tms": rate_cut(...)}, params, closure)`; cuts of different
sizes go in one dict, `{**rate_cut(...), **rate_cut(...)}`.

Unemployment (GEMPACK's `swap qe(f,r) = pebfactreal(f,r)`) is a closure with a
name, `ClosureConfig.unemp({"LABOR": ["USA"]})`; see {doc}`gtap_closures`.
An exercise that needs a closure with no name (a quantity target) changes one
block in the shock period with `@overwrite`; see {doc}`architecture`. Hooks last for the whole Python process: call
`overwrite.clear()` before registering the hooks of a new exercise (equilibria
warns when it builds a model with hooks left from a previous build).

## Step 3: Read the welfare effect

`regional_ev` computes the equivalent variation of each regional household
as GTAP defines it (`gtapv7.tab` §11): the income that, at the prices before
the shock, reaches the utility after it, minus the income before. It works on
the solved model and leaves it as it was.

```python
from equilibria.gtap import regional_ev

print(regional_ev(m))  # in units of regy
# {'USA': -0.1243..., 'ROW': 0.1059...}
```

The exporter loses and the region that raised the tariff gains, as expected.
`regional_ev` is tested against GEMPACK's EV on five exercises from the
Burfisher book, within 0.1 % of income. `welfare_decomposition` splits that EV
into taxes, terms of trade, investment-saving and the other contributions, as
RunGTAP does: see {doc}`welfare_decomposition`.

## Step 4: Read the results in GEMPACK's names

`results(ex)` turns the solved exercise into the % changes a GEMPACK user
reads in a `.sl4`: one `pandas.DataFrame` per % variable of GTAP v7 (`qo`,
`qxs`, `ppd`, `tot`, `yev`, ...), indexed by GEMPACK's sets in GEMPACK's order,
and a one-screen summary by region (EV, real GDP, exports and imports). Each
variable comes from the equation that defines it in `gtapv7.tab`
(`compare/maps/gtap7.yaml` and `compare/gtap7_report.py`); the share-weighted
indices (`ppriv`, `pxwreg`, `psw`...) are Divisia indices along GEMPACK's path,
integrated here between the two solved points. `gtap7_report.excluded()` lists
what is not reported and why: the policy instruments (the inputs of a run) and
the terms-of-trade decomposition.

```python
from equilibria.gtap import results

r = results(ex)
print(r)  # the summary; in a notebook, `r` shows it as a table
#            EV      qgdp    exports    imports
# REG
# USA -0.124377 -0.059303 -11.346026 -13.811995
# ROW  0.105939 -0.015694  -1.045309  -0.013728
print(sorted(r.tables)[:6])
# ['pds', 'pe', 'pfactor', 'pfactwld', 'pgdp', 'pinv']
print(r.tables["qxs"].loc[("MFG", "USA", "ROW"), "pct"])  # % change of the taxed route
# -25.98...
```

`r.summary` is the summary as a `DataFrame` and `r.ev` the EV by region (the
same numbers as `regional_ev`). `exports` and `imports` are the % change of the
sum of the region's bilateral flows `xw`; `qxw` in `r.tables` has the
GEMPACK aggregate at FOB weights. A cell whose `check` value is 0 has no %
change: `r.undefined[var]` lists those cells (the 32 variables of `gtap7.yaml`
report 0 there, the rest leave them out).

## Step 5: Check the result against GAMS

This step needs a checkout of the repository: it reads the 3×3 dataset in
`data/gtap7/gtap7_3x3` and the GAMS solution of its default shock recorded
next to it (`reference` finds the folder). `equilibria.compare` lines the two
solutions up cell by cell; the mapping file says which GAMS name matches which
equilibria name. The GAMS run keeps the data's sign for the factor subsidies
(`fbep="header"`), so Python is built with the same sign
(`va_subsidy_basis="gempack"` on the closure). It also solves an elasticity of
exactly 1 at 1.01, where GEMPACK and `gtap_default()` use 1: `unit_sigma="gams"`
asks for the 1.01.

```python
from equilibria.compare import Mapping, compare, from_gdx, from_pyomo
from equilibria.sources import reference

params3 = load("gtap7_3x3")  # the dataset in data/gtap7/gtap7_3x3
# the closure of the GAMS run: fixed trade balance (capFix)
closure3 = ClosureConfig.gtap_default(
    savf_flag="capFix", va_subsidy_basis="gempack", unit_sigma="gams"
)
ex3 = Exercise(
    GTAP(params3, closure3, residual_region="ROW"), gtap_static("gtap", solve_check=True)
)
ex3.run()
m3 = ex3.model.pyomo

report = compare(
    from_gdx(
        reference("gtap7_3x3", "gams", form="mcp", mode="gtap", ifsub=0, fbep="header")
        / "out.gdx",
        period_dim=-1,
    ),
    from_pyomo(m3, period_dim=-1),
    Mapping.from_yaml("tests/compare/gtap3x3_minimal.yaml"),
)
for t in ("check", "shock"):
    cells = [c for c in report.cells if c.period == t]
    print(t, sum(c.passed for c in cells), "of", len(cells), "cells within 0.1 %")
# check 21 of 21 cells within 0.1 %
# shock 21 of 21 cells within 0.1 %
```

No shock is given here, so the exercise writes the GAMS default (+10 % on
every tariff power), the same shock GAMS solved. Compare `check` and
`shock`, the periods both sides solve: in `compStat` GAMS does not solve
`base`, and its `base` levels are the initial values from `cal.gms`, not an
equilibrium.

The full set of gates (MCP, NLP and the `.nl` structure against GAMS, levels
against GEMPACK) runs with:

```bash
uv run python scripts/gtap/run_parity_gates.py --quick
```

## Step 6: Replicate a recorded GEMSIM run

In a checkout, the repository's `data/` folder holds GEMSIM runs of Burfisher's
exercises on `nus333` (Gragg 2-4-6, with their levels). `experiments` lists them;
`replicate` reads one's `run.cmf` (parameter file, closure, shock), runs it and
compares every cell in levels with GEMSIM's (the map `compare/maps/gtap7.yaml`):

```python
from equilibria.gtap import experiments, replicate

print(len(experiments("nus333")))  # 43
print(replicate("nus333", "tbl46a").over_tolerance())  # [] = replicates GEMSIM
```

A run whose command file the door cannot express (another swap, another
`Exogenous` list, a `target%` line) raises `NotImplementedError` naming it.

## Conventions

* **Closure**: `ClosureConfig.gtap_default()` is RunGTAP's default; the
  other usual closures (fixed trade balance, sluggish capital, unemployment,
  targets with `@overwrite`) are in {doc}`gtap_closures`.
* **Residual region**: the region whose income equation is replaced by
  Walras's law (GAMS's `rres`). Pass it explicitly, as above. Under the
  `capFix` savings closure `"auto"` picks the region with the largest base
  investment, which helps PATH on large aggregations.
* **Shock formula**: the shock reads each number as the GEMPACK %
  change and picks the conversion from the instrument: tax shocks act on
  the power `1 + t`, as in GAMS (see Step 2).
* **Blocks**: `GTAP` builds the model from the GTAP blocks (`builder="blocks"`,
  the default).

## Troubleshooting

| Symptom | Likely cause / fix |
|---------|--------------------|
| `path_capi_python` cannot be imported | The `path-capi-python` checkout is not where equilibria looks; set `EQUILIBRIA_PATH_CAPI_SRC` (see {doc}`path_capi`). |
| PATH cannot find its library | Set `EQUILIBRIA_PATH_CAPI_LIB_DIR` to the directory with `libpath` and `liblusol` (see {doc}`path_capi`). |
| `check` differs from `base` | The model does not reproduce its benchmark: check the dataset and the closure before reading any shock result. |
