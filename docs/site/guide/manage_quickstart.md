# MANAGE-WB: your own shock on a country

The `manage` template is the World Bank's MANAGE-WB for a country of the GTAP 9 Data
Base: 2014 calibrated, then one year at a time, to 2030. The examples use Ghana, whose baseline and
recorded shocks match GAMS ({doc}`manage_parity_matrix`).

This guide covers:

1. The data of a country: two ways.
2. The baseline, one year or to 2030, and its results.
3. Your own shock.
4. Steps, and the sign check.
5. Checking that the model replicates GAMS.

Everything comes from one place, the door `equilibria.manage`
({doc}`../api/manage`).

## Prerequisites

```bash
pip install equilibria
conda install -c conda-forge ipopt   # the solver MANAGE uses (the ipopt executable)
```

To solve on JAX instead, install `pip install "equilibria[family]"` and write
`MANAGE(..., backend="family")`. Nothing else in this guide changes, and IPOPT is not needed.

Four bases ship inside the package: Ghana as `gha_gtap9` (2014 and 2015), `gha_gtap9_years`
(every year to 2030) and `gha_gtap9_vintages` (the same with {ref}`old and new capital
<manage-two-capitals>`), and Costa Rica as `cri_gtap9` (every year to 2030). Each is the baseline GDX of GAMS's run, and the calibration is
read from it. The recorded shock runs (Step 5) live in the repository's
`data/manage/` folder, so Step 5's `replicate` needs a checkout of the repository.

## Step 1: The data of a country

There are two ways to get them, and everything after is the same:

| | `load("gha_gtap9")` | `build_country("GHA")` |
|---|---|---|
| What it does | Opens data already made | Makes the data from GTAP 9 |
| Made by | The World Bank's program, in GAMS | Python, with no GAMS |
| Countries | Ghana and Costa Rica, or your own GAMS file | Nearly all of the 140 regions of GTAP 9 |
| Emissions | As that program leaves them, with a mistake in the units | In CO2 equivalent, scaled to the national inventory |
| Use it to | Check that the model gives what GAMS gives | Study a country |

```{warning}
For carbon taxes, emission targets or any result on emissions use `build_country`, for Ghana
(`"GHA"`) and Costa Rica (`"CRI"`) too. In the bases of `load`, Ghana has less than half of its emissions.
```

{ref}`manage-another-country` has the details of `build_country`. The rest of this step uses `load`:

```python
from equilibria.manage import load

data = load("gha_gtap9")
print("Activities:", len(data.sets["a"]))
print("Commodities:", len(data.sets["i"]))
# Activities: 61
# Commodities: 60
```

`load` also takes the `GHA_BaU.gdx` file of a MANAGE baseline run (GAMS names it after the
region), or a folder that holds one.

(sam-manage)=
## The SAM behind it

This is `SAM0`, the SAM of Ghana that GAMS calibrates from, with its 142 accounts added up.
The row receives and the column pays, in percent of GDP ({doc}`sam_accounts` explains how
to read it and compares it with the other models).

```{raw} html
:file: ../../assets/sam/manage.svg
```

Each arrow follows the money, and its number is the flow in percent of GDP. A faded box is an
account this model does not have. The drawing leaves out transfers, interest, stocks
and margins; the table below has every flow.

<!-- sam:manage -->

| receives ↓ pays → | ACT | COM | FAC | HHD | ENT | GOV | TAX | INV | DEBT | ROW | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **ACT** activities: `a-*` |  | 167.3 |  |  |  |  |  |  |  |  | 167.3 |
| **COM** commodities: `c-*` | 76.4 |  |  | 68.4 |  | 19.2 |  | 29.5 |  | 27.0 | 220.5 |
| **FAC** factors: `f-*` | 89.1 |  |  |  |  |  |  |  |  |  | 89.1 |
| **HHD** households: `h-*` |  |  | 77.4 |  | 2.1 | 1.5 |  |  | 0.7 | 0.1 | 81.7 |
| **ENT** enterprises: `e-*` |  |  | 11.7 |  |  |  |  |  |  |  | 11.7 |
| **GOV** government: `g-*` |  |  |  |  |  |  | 20.4 |  | 1.1 | 4.8 | 26.2 |
| **TAX** taxes: `t-*` | 1.8 | 9.1 |  | 9.5 |  |  |  |  |  |  | 20.4 |
| **INV** saving and investment: `i-*` |  |  |  | 2.8 | 9.6 |  |  |  |  | 17.1 | 29.5 |
| **DEBT** interest on debt: `debt_0` |  |  |  | 1.0 |  | 5.6 |  |  |  | 0.1 | 6.7 |
| **ROW** rest of the world: `w-*` |  | 44.2 | 0.1 |  |  |  |  |  | 4.9 |  | 49.2 |
| **Total** | 167.3 | 220.5 | 89.1 | 81.7 | 11.7 | 26.2 | 20.4 | 29.5 | 6.7 | 49.2 |  |

<!-- /sam -->

What to look at:

- **Interest on the debt has its own account**, `debt_0`. Households, the government and the
  rest of the world pay interest into it, and it pays out to whoever lent. No other model
  here has it.
- **Enterprises save.** They receive part of the income of capital, and they save most of it.
- **Every factor has its tax.** The accounts `t-*` are one per factor, plus production, sales,
  imports, exports and income.
- **Foreign saving is large.** Ghana imports more than it exports, and the cell INV, ROW pays
  for it.

**What is checked.** `load` stops when the data are wrong and says what is wrong: an account
of the SAM that does not balance, a flow with the wrong sign, or a 2014 value that is not the
one in the SAM. Output by good and exports are not compared, because GAMS holds some goods in
tonnes.
`equilibria doctor manage` looks at the model and not at the SAM: it solves a tariff shock, and
checks that every equation holds, that Walras' law holds and that JAX, if it is installed, reaches the
same solution as Pyomo (about 40 s). `equilibria doctor manage gha_gtap9_years` also solves an
emission target over two years and checks each one. The doctor does not measure the calibration or homogeneity,
because the next year adds capital, debt and population to the last one.

## Step 2: The baseline year

```python
from equilibria.manage import Exercise, MANAGE, manage_one_year, results

ex = Exercise(MANAGE(dataset=data), manage_one_year())
ex.run()                       # 2014 calibrated, 2015 solved (about 12 s)
print(results(ex).summary.round(4))
#                         2014         2015   pct
# variable cell
# rgdpmp   rgdpmp   100000.0000  102178.2100  2.1782
# pgdpmp   pgdpmp        1.0000       1.0116  1.1623
# cpi      cpi           1.0000       1.0099  0.9915
# rTotExp  rTotExp   27028.8842   29129.6878  7.7724
# rtotimp  rtotimp   44165.5393   47089.6457  6.6208
```

The summary is real GDP (`rgdpmp`), the GDP deflator (`pgdpmp`), the consumer
price index (`cpi`) and real total exports and imports (`rTotExp`, `rtotimp`),
in GAMS's names and units (GDP = 1e5 in 2014). `results(ex).tables` has one
table per variable, every cell, with the same columns.

To go on year by year, load `gha_gtap9_years` and use `manage_years(last)`: it solves every year
from 2015 to `last`, each from the one before it.

```python
from equilibria.manage import manage_years

base = MANAGE(dataset=load("gha_gtap9_years"))
bau = Exercise(base, manage_years(2016))
bau.run()                      # 2 years, about 15 s; to 2030, about 3 minutes
print(results(bau).summary.round(4))
#                         2014         2015         2016      pct
# variable cell
# rgdpmp   rgdpmp   100000.0000  102178.2100  105701.1001   5.7011
# pgdpmp   pgdpmp        1.0000       1.0116       1.0242   2.4205
# cpi      cpi           1.0000       1.0099       1.0199   1.9920
# rTotExp  rTotExp   27028.8842   29129.6878   33273.3163  23.1028
# rtotimp  rtotimp   44165.5393   47089.6457   52522.5427  18.9220
```

There is a column per year, and `pct` is the change from 2014 to the last one. On JAX the run to 2030
takes 78 s.

Every year matches GAMS. Three results of the baseline to 2030 come from the model's rules and say
little about Ghana: `interest` falls to almost 0 in 2017, when the government starts to run a
surplus and stops borrowing; the average interest on foreign debt falls in 2029, when the debt of
2014 stops counting in the average; and electronics (`a-ele`) grows 127 times from almost nothing.

The baseline closure is GAMS's task Baseline: real GDP is **fixed** in 2015 at
its growth target (+2.18%). A shock does not move real GDP under this closure;
it moves prices, the mix of output and trade.

(manage-dynamic-calibration)=
### Where the growth comes from

The model does not predict growth. You give it a path of GDP and of population, and the baseline
finds the productivity that goes with them. This is the dynamic calibration, and it happens inside
`manage_years`: each year is calibrated while it is solved.

| What | In the data | Where it comes from |
|---|---|---|
| Real GDP | `p_GDP` | the World Bank's growth projections (`MFMODgdp.gdx`), from the GDP of the SAM on |
| Population by age group | `p_popT` | the United Nations' projections (`unPop.gdx`) |
| Labour productivity | `chixFacL` | **found by the model**: one number a year, the same for every kind of labour |

From one year to the next:

- real GDP is fixed at `p_GDP` of the year;
- the supply of labour grows with the population from 15 to 64 years, and transfers from abroad
  with the whole population or with GDP;
- capital is last year's, less depreciation, plus last year's investment. It is one stock that moves
  freely between activities and earns the same rent in all of them (putty-putty), unless you load
  a base with {ref}`old and new capital <manage-two-capitals>`;
- debts carry over, and the interest is paid on them;
- the other exogenous values (tax rates, world prices) stay at last year's level.

`load` reads the first two and the productivity that GAMS found. The solve finds its own, and it is
the same:

```python
years = load("gha_gtap9_years")
gdp, pop = years.params["p_GDP"], years.params["p_popT"]
print(f"{gdp['2016',] / gdp['2015',] - 1:.2%}")                      # 3.45%
print(f"{pop['P1564', '2016'] / pop['P1564', '2015'] - 1:.2%}")      # 2.63%
print(f"{years.productivity['2016']:.4f}")                          # -0.0396
print(f"{bau.model.value('chixFacL', (), '2016'):.4f}")             # -0.0396
```

The number is the distance from 2014: in 2016 labour is 4 % less productive than in 2014, and in
2030 it is 23 % more productive.

A policy uses that productivity and leaves GDP free, so the change in GDP is the effect of the policy.

(manage-own-projections)=
### Your own path of GDP and population

`project` puts your growth, in percent, in the place of the one in the data. A year you do not name
keeps its own rate, and so does an age group. The groups are `PLT15` (under 15), `P1564` (15 to 64,
the labour supply) and `P65UP`; a single number is for everyone:

```python
from equilibria.manage import project

own = project(years, gdp_growth={2016: 5.0}, population_growth={2016: {"P1564": 2.0}})
other = Exercise(MANAGE(dataset=own), manage_years(2016))
other.run()
print(f"{other.model.value('chixFacL', (), '2016'):.4f}")           # -0.0149
```

More growth with fewer workers needs more productivity: -0.0149 in 2016 in the place of -0.0396.

The productivity that `load` reads belongs to GAMS's path, so a policy on your own path needs your
baseline. Without it, `policy_exercise` and `target_exercise` stop and say so:

```python
from equilibria.manage import SHOCKS, policy_exercise

vat = policy_exercise(SHOCKS["vat_up"], 2016, 2016, MANAGE(dataset=own), baseline=other)
vat.run()
print(results(vat).against(results(other)).summary.loc["rgdpmp"].round(2))   # -0.98 in 2016
```

(manage-own-depreciation)=
#### Your own depreciation

Depreciation is not in the data. The World Bank's program writes an average of **4 % for every
country**, the rate GTAP assumes, and works out the capital of 2014 from it: GTAP gives what wears out
in a year, and the capital is that over the rate. `depreciation` takes the two cases:

```python
faster = project(years, depreciation=5.0)              # every year, 2014 too
later = project(years, depreciation={2020: 5.0, 2021: {"a-ely": 8.0}})   # those years only
print(f"{faster.base['kstock'][()] / years.base['kstock'][()]:.2f}")     # 0.80
print(f"{later.base['kstock'][()] / years.base['kstock'][()]:.2f}")      # 1.00
```

With another rate from the start, the capital of 2014 is another one, the activities keep their
proportions, and the baseline finds another productivity: 17 % more than 2014 in 2030 with 6 %, in the place of 23 %.
A year you do not name keeps its own rate. For a rate far from 4 %, run it with
`MANAGE(..., backend="family")`: with 5.5 or 6 %, Pyomo's solver stops in 2015 and says so.

This is compared with GAMS run on other paths of GDP and population, a baseline and a policy, to
2030 (`data/manage/gha_gtap9_projections`), and with two baselines of another depreciation
and the VAT policy on the 6 % one (`data/manage/gha_gtap9_depreciation`): every cell is within the tolerance.

(manage-two-capitals)=
### Old and new capital

With one stock of capital, a machine of the oil industry can work in a farm next year. So an
activity that loses its market shrinks at once, and its capital earns the same as any other. The
other choice (putty-clay) is that last year's capital stays in its activity, less what wears out,
and only the new one goes where it earns more. `load("gha_gtap9_vintages")` is Ghana that way:

```python
two = Exercise(MANAGE(dataset=load("gha_gtap9_vintages")), manage_years(2015))
two.run()
used = two.model.values("rrat", "2015")      # the old capital in use, over what there is
print({a: round(v, 2) for (a,), v in used.items() if 0 < v < 0.99})
# {'a-oil': 0.84, 'a-omf': 0.73}
rent, trent = two.model.values("pxfac_preTax", "2015"), two.model.value("trent", (), "2015")
print(f"{rent['f-Capital', 'a-oil'] / trent:.2f}")       # 0.79
```

In 2015 the oil industry leaves 16 % of its old capital idle, and the rest earns 21 % less than new
capital. Every other step of this guide is the same: a policy, your own growth, the JAX backend.

| | One stock (`gha_gtap9_years`) | Old and new (`gha_gtap9_vintages`) |
|---|---|---|
| Capital of last year | Moves to any activity | Stays in its own |
| An activity that shrinks | Sells its capital | Leaves part of it idle, at a lower rent |
| The old capital and labour | One elasticity | A lower elasticity than the new |
| Oil output in 2030 | 100 | 120 |
| Electronics output in 2030 | 100 | 83 |

Use it when the question is how fast an activity adjusts, or who loses in the first years. The
effect of a policy on GDP is close in both: the VAT 2 points higher takes 1.04 % off GDP in 2016
with one stock and 0.93 % with two.

In the results, `xfac` and `pxfac` are the factors and the prices of the old capital, and `xfacNew`
and `pxfacNew` those of the new one: what an activity uses is the sum of the two. For another
country, use `build_country("COL", vintages=True)` ({ref}`manage-another-country`), or run MANAGE-WB in
GAMS with `vintages` and `updateOldVintage` on and give `load` the file.

Every cell is compared with GAMS, for the baseline and the VAT policy, to 2030
(`data/manage/gha_gtap9_vintages`).

(manage-another-country)=
### Another country

`build_country` makes the data of a region of GTAP 9, with no GAMS: its SAM, its debt, its land and
emissions, and the calibration of 2014. The codes are GTAP's (`"COL"` is Colombia). It takes some
seconds, and the result is kept in `~/.cache/equilibria/manage` (or `$EQUILIBRIA_MANAGE_CACHE`):

```python
from equilibria.manage import build_country

colombia = build_country("COL", last_year=2016)
sold = sum(v for (good, buyer), v in colombia.params["sam"].items() if buyer == "w-ww_world" and good[:2] == "c-")
print(colombia.years)                          # ('2014', '2015', '2016')
print(f"exports: {sold / 1000:.1f} % of GDP")  # exports: 16.4 % of GDP
```

From there it is the same as with Ghana: `MANAGE(dataset=colombia, backend="family")`. A policy needs
the baseline of the country first, as with your own path of GDP (`baseline=`). Installed with pip, the
first call downloads the World Bank's data (26 MB). `options=` takes `SAMOptions`
(`equilibria.templates.manage.build.sam`), the assumptions about the domestic debt. `vintages=True`
gives the country old and new capital ({ref}`manage-two-capitals`):

```python
two = build_country("COL", last_year=2016, vintages=True)
print(two.vintages, colombia.vintages)   # True False
```

It is compared with the program of the World Bank in GAMS (`data/manage/gtap9_build`). From the same
SAM, the calibration of Ghana and Costa Rica is the same. For Colombia, not used to write the code,
GDP is within 0.002 % to 2019. With old and new capital, and from the same SAM, Colombia is solved to
2019 within 0.01 % of GAMS in every variable but the emissions (`data/manage/col_gtap9_vintages`).
Five things to know:

- **Emissions.** In the World Bank's file of GTAP 9 methane, nitrous oxide and fluorinated gases are in
  tonnes of the gas, and its program takes them as CO2 equivalent. They are converted here (21 for
  methane, 310 for nitrous oxide, as in GTAP's file). With no conversion the solve that moves them to
  the national inventory is infeasible in 116 of the 117 regions with one, and the program goes on:
  `load("gha_gtap9")` has 12.4 Mt for Ghana, and its inventory is 27.8. Use `build_country` for
  carbon taxes and emission targets.
- **Waste.** The program gives the inventory of waste to the water sector, and GTAP has the methane of
  landfills in public services (`osg`): 1,300 Mt in the world, and 1,262 in the inventories. Here it
  goes to public services; `build_country("COL", waste="wtr")` is the program's choice.
- **Balancing.** GAMS stops at its tolerance and Python at the optimum, so small cells differ. Ghana
  exports nearly all the electronics it has, and there the difference reaches 1.6 % of a flow.
- **Countries with no data on foreign debt** (74 of the 140 regions) have none.
- **Not every country reaches 2030.** With a fall of GDP of 18 % in 2020, the debt of Panama
  grows without limit and 2021 is not solved; `require_solved()` says so. Regions with no projection
  of population (such as `XSM`) are refused.

### A policy over the years

To see what a policy does to GDP over the years, `policy_exercise` uses GAMS's task Simulation:
labour productivity stays at the baseline's level of each year and real GDP is **free**. The shock
starts in the year you give and stays. A VAT 2 points higher from 2016 on lowers real GDP by 1.0 %
in 2016; by 2030 GDP is 0.2 % above the baseline, as there is more public saving and more capital:

```python
from equilibria.manage import SHOCKS, policy_exercise

policy = policy_exercise(SHOCKS["vat_up"], 2016, 2016, base)   # start, last year
policy.run()
gap = results(policy).against(results(bau))                    # percent, year by year
print(gap.summary.round(2))
#                   2014  2015   2016
# variable cell
# rgdpmp   rgdpmp    0.0   0.0  -1.04
# pgdpmp   pgdpmp    0.0   0.0   1.31
# cpi      cpi       0.0   0.0   1.28
# rTotExp  rTotExp   0.0   0.0 -16.26
# rtotimp  rtotimp   0.0   0.0 -10.21
```

`against` compares two runs of the same base, and `gap.tables` has every variable. Your own shock
(Step 3) goes in the place of `SHOCKS["vat_up"]`: `policy_exercise` builds its closure.

An emission target works the other way round: you give the emissions, and the model finds the tax.
`target_exercise(0.10, 2030, base)`, also in `equilibria.manage`, holds total greenhouse gases on a path
below the baseline's (1.3 % less in 2015, 11.3 % less in 2030) and finds the tax per unit of them
that gets there each year; the government keeps the revenue. In 2030 real GDP is 0.06 % below the
baseline, carbon dioxide 11 % below and the fluorinated gases 67 % below. The path is the one of
MANAGE's own file `redGhg.inc`: year number *n* of the run (2014 is 1) emits
`1 - cut * n / (years - 2)` of the baseline, so the last year goes a little past the cut you ask
for. That file asks for a cut of 0.5; with it GAMS does not solve 2015 on this data, so the
recorded GAMS run uses 0.10.

## Step 3: Your own shock

A shock is a GAMS shock file written as data: each `Change` fixes its cells at
`scale` times last year's level plus `add`. Ghana cuts every import tariff by
20%:

```python
from equilibria.manage import Change, ClosureConfig, Shock, cells_over, manage_shock_year, shock

cut = Shock("tariff_cut", (Change("tImp", cells_over("iImp"), scale=0.8),), steps=3)
closure = ClosureConfig.baseline().holding(cut, data)
ex = Exercise(
    MANAGE(dataset=data, closure=closure),
    manage_shock_year(steps=cut.steps),
    shock=shock(cut, data, closure),
)
ex.run()
print(results(ex).summary.round(4))
#                         2014         2015     pct
# variable cell
# rgdpmp   rgdpmp   100000.0000  102178.2100    2.1782
# pgdpmp   pgdpmp        1.0000       1.0446    4.4635
# cpi      cpi           1.0000       1.0255    2.5469
# rTotExp  rTotExp   27028.8842   62783.0311  132.2813
# rtotimp  rtotimp   44165.5393   81323.0087   84.1323
```

`cells_over("iImp")` is one cell per member of the run's set `iImp` (every
imported good); `cell(...)` names a single cell. `shock` checks the shock before
anything is built: an unknown variable, a set with no members, or a cell the
baseline leaves free is an error that names it.

`holding` is the closure for this shock: a cell the shock fixes that the
baseline leaves free must be held, as GAMS's `.fx` does. Tariffs are fixed in
the baseline, so `holding` adds nothing here; `gov_spending`, which fixes the
government's share of GDP, needs it.

Trade responds strongly under this closure, in GAMS as well: with real GDP held
at its target, GAMS's recorded `tariff_half` (tariffs halved) takes real exports
from 29,130 to 105,425.

## Step 4: Steps and the two checks

`steps` applies the shock in equal steps, each solved from the last. Some shocks
need more than one: from the baseline, IPOPT can reach a second root of the
system where an output turns negative, a root GAMS's model does not exclude
either. `results` checks every free quantity and price: if one changes sign from
one year to the next, it logs a WARNING that names the cells and says to raise
`Shock.steps`.

The tariff cut above gives the same point in 1 step and in 3 (measured). In 2
steps it reaches the other root, and `results` warns (83 cells change sign,
`x('a-omf', 'c-omf')` 173.6 → -9295 first).

**Every year of a run.** The run checks each year as it solves it: a year where an equation does not
hold, or Walras' law does not, is not reported as solved. `diagnose` prints what it measured:

```python
from equilibria.doctor import diagnose

diagnose(ex)   # per year: solver, Walras, equations, floors and changes of sign
```

**More than one solution.** The equations of a year can hold at more than one point. Some of
these points have negative quantities, and the sign check finds them. Others can have every sign
right, and the check does not see them. For a shock that has no GAMS run to compare with, use
`check_steps`: it solves the exercise again with steps half as long, and lists the cells that
changed.

```python
from equilibria.manage import check_steps

moved = check_steps(ex)        # solves ex once more
print(len(moved))
# 0
```

An empty table means that both runs reach the same solution. If it has rows, the result depends on
the steps: raise `Shock.steps` until it stops changing. It is evidence, not a proof. One case it
finds: halving the tariffs on JAX in one long step ends with no electricity output at all. Every
equation holds and no sign changes, and `check_steps` lists 8,522 cells.

On JAX every year and every shock is walked in steps, and a step where a sign changes is taken
again at half its length. A shock takes 10 steps, or `Shock.steps` if it is more.

The World Bank's manual ([Beyene et al., 2025][manual], page 78) says that start values "should not
change the simulation results". It does not discuss a second solution. Its GAMS code moves zero and
negative values back towards last year's between failed attempts, and a solve that ends well is
checked for its status and Walras' law, not for signs.

## Step 5: Check that the model replicates GAMS

```python
from equilibria.manage import experiments, replicate

print(experiments())
# ('baseline', 'tariff_half', 'vat_up', 'oil_price', 'agri_labour', 'gov_spending',
#  'baseline_2030', 'vat_up_2016', 'agri_labour_2016', 'ghg_target_10')
r = replicate("vat_up")
print(r)
print(r.over_tolerance())
# MANAGEReplication('vat_up'; 2014: 162973/162973 cells; 2015: 165978/165978 cells)
# []
```

`replicate` runs a recorded GAMS run through the door and compares every cell of
every year with GAMS (`equilibria.compare` with the `manage` map: 1e-6 relative,
1e-8 absolute floor). `over_tolerance()` lists the variables with a cell off the
tolerance, and is empty when the run replicates. `replicate("vat_up", backend="family")` does it on
JAX. The last four runs go to 2030, or to the year you give:
`replicate("ghg_target_10", backend="family", last=2018)`. {doc}`manage_parity_matrix`
has every recorded run.

## What this port does not cover

The original, [MANAGE-WB on GitHub][repo], does more than this template:

- **Other data.** Here it is GTAP 9. The original also updates the SAM to macro totals. A country other than
  Ghana and Costa Rica comes from `build_country`.
- **Calibration from your own SAM.** `build_country` starts from GTAP, and the bundled bases from GAMS's
  baseline.
- **Optional modules.** Climate damages, forward-looking expectations, and endogenous technology
  with markups are off, as in the GAMS runs compared here.
- **Sensitivity analysis and stochastic simulation.** They are not here.

The [manual][manual] documents all of them, and the World Bank's
[model page](https://www.worldbank.org/en/programs/economicpolicy-macro-modeling/cge) links to the
current version.

[manual]: https://documents.worldbank.org/en/publication/documents-reports/documentdetail/099543511132534267
[repo]: https://github.com/worldbank/MANAGE-WB
