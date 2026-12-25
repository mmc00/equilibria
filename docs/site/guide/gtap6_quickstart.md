# GTAP 6.2: from zero to your own shock

The `gtap6` template is Purdue's GTAP 6.2 (`gtap.tab`, the GEMPACK version)
written in levels from equilibria's blocks. Its results match the reference in
every percent cell and updated value of the 20 recorded runs on 3x3 and 10x7
({doc}`gtap6_parity_matrix`). The runs were recorded on the GTAP 10A bases with
RunGTAP's GTAP 6.2 program (CORRSENS `gtap.exe`, `data/gtap6_rungtap`), which
solves the TABLO as GEMSIM does; the tool name and the variable names stay
GEMSIM's. `gtap6_20x41` is data only.

This guide covers:

1. Loading a base.
2. Running your own shock and reading the results.
3. What `results` does with the steps (and how to make it faster).
4. Changing the closure.
5. Checking that the model replicates GEMSIM.

Everything comes from one place, the door `equilibria.gtap6`. Each name is the
same object as in its own module ({doc}`../api/gtap6`), so you still build every
piece and see it.

## Prerequisites

```bash
pip install "equilibria[family]"   # JAX for backend="family"; plain `equilibria` for Pyomo only
conda install -c conda-forge pymumps   # the sparse solver GTAP 6.2 uses
```

Without PyMUMPS the runs fall back to scipy's direct LU, which is fine for this
base but may not finish on a large one; `pip` cannot install MUMPS (see
{doc}`installation`, also for Windows).

The base `gtap6_3x3` ships inside the package. The recorded runs (for
Step 5) live in the repository's `data/gtap6/` folder, so Step 5 needs a
checkout of the repository.

## Step 1: Load a base

```python
from equilibria.gtap6 import load

data = load("gtap6_3x3")
print("Regions:   ", data.reg)
print("Goods:     ", data.trad)
print("Endowments:", data.endw)
# Regions:    ('USA', 'EU_28', 'ROW')
# Goods:      ('Food', 'Mnfcs', 'Svces')
# Endowments: ('Land', 'UnSkLab', 'SkLab', 'Capital', 'NatRes')
```

`load` takes, in this order: the name of a base in the package (`gtap6_3x3`),
the name of a dataset in the repository's `data/` folder (in a checkout:
`gtap6_10x7`, `gtap6_20x41`), or the path of any folder with `basedata.har`,
`sets.har` and `default.prm` of a GTAP 6 aggregation. A missing file is a
`FileNotFoundError` that names the folder and the file.

`load` also looks at the data, and stops with a `ValueError` that names the account, the
cell and the gap when they are wrong: a header is missing, has a wrong sign or its regions
in another order, or the flows do not balance (imports and their uses, cif and fob values,
transport margins, and each region's saving and imports against its investment and exports).
It cannot see a domestic sale that is wrong, or a flow that is wrong only before or after
tax: a GTAP 6 base has no value of output to compare with, so these only change a tax rate.

(sam-gtap6)=
## The SAM behind it

GTAP 6 does not come as a SAM either, but the flows of a region make one. This is the United
States in `gtap6_3x3`. The row receives and the column pays, in percent of GDP ({doc}`sam_accounts` explains how
to read it and compares it with the other models).

```{raw} html
:file: ../../assets/sam/gtap6.svg
```

Each arrow follows the money, and its number is the flow in percent of GDP. A faded box is an
account this model does not have. The drawing leaves out transfers, interest, stocks
and margins; the table below has every flow.

<!-- sam:gtap6 -->

| receives ↓ pays → | ACT | COM | FAC | REG | HHD | GOV | TAX | INV | ROW | Total |
|---|---|---|---|---|---|---|---|---|---|---|
| **ACT** activities: `PROD_COMM` |  | 175.5 |  |  |  |  |  |  |  | 175.5 |
| **COM** commodities: `TRAD_COMM` | 82.6 |  |  |  | 69.1 | 14.8 |  | 19.6 | 11.5 | 197.6 |
| **FAC** factors: `ENDW_COMM` | 84.1 |  |  |  |  |  |  |  |  | 84.1 |
| **REG** regional household: `REG` |  |  | 60.5 |  |  |  | 27.1 |  |  | 87.6 |
| **HHD** households: `VDPA`, `VIPA` |  |  |  | 69.1 |  |  |  |  |  | 69.1 |
| **GOV** government: `VDGA`, `VIGA` |  |  |  | 14.8 |  |  |  |  |  | 14.8 |
| **TAX** taxes: two prices of a flow | 8.8 | 7.2 | 11.2 |  |  |  |  |  |  | 27.1 |
| **INV** saving and investment: `CGDS`, `SAVE`, `VDEP` |  |  | 12.4 | 3.7 |  |  |  |  | 3.5 | 19.6 |
| **ROW** rest of the world: the other regions |  | 15.0 |  |  |  |  |  |  |  | 15.0 |
| **Total** | 175.5 | 197.6 | 84.1 | 87.6 | 69.1 | 14.8 | 27.1 | 19.6 | 15.0 |  |

<!-- /sam -->

What to look at:

- **The accounts are the ones of GTAP 7** ({ref}`its SAM <sam-gtap7>`): a regional household
  receives all the income and divides it. From the same GTAP 10A data the two versions give
  the same SAM.
- **Each sector makes one good**, so there is no make matrix.
- **Investment is one more sector**, `CGDS`, which buys goods and uses no factors.
- **The output tax is not in the file.** The TABLO takes it as sales less costs, so a wrong
  domestic sale shows up as a tax and not as an error.

Where each cell comes from (a header that ends in `A` is at agents' prices, and one in `M` at
market prices):

| Cell (row, column) | Headers of `basedata.har` |
|---|---|
| ACT, COM | the costs: `VDFA + VIFA + EVFA`, without `CGDS` |
| COM, ACT | `VDFA + VIFA`, without `CGDS` |
| FAC, ACT | `VFM` |
| TAX, ACT | `EVFA - VFM` |
| TAX, COM | output: sales (`VDPM + VDGM + VDFM + VXMD + VST`) less costs; uses: `VDPA + VIPA + VDGA + VIGA + VDFA + VIFA` less the same in `M`; exports `VXWD - VXMD`; imports `VIMS - VIWS` |
| TAX, FAC | `VFM - EVOA` |
| REG, FAC | `EVOA - VDEP` |
| COM, HHD and HHD, REG | `VDPA + VIPA` |
| COM, GOV and GOV, REG | `VDGA + VIGA` |
| COM, INV | `VDFA + VIFA` of `CGDS` |
| INV, REG and INV, FAC | `SAVE`; `VDEP` |
| ROW, COM and COM, ROW | `VIWS`; `VXWD + VST` |

`load` checks the balances listed in Step 1. `equilibria doctor gtap6 DATA` then solves the
model on the data and checks the calibration, a tariff shock, Walras' law and homogeneity
({doc}`sam_accounts` has the limits).

## Step 2: Your own shock

An `Exercise` puts three pieces together: the template (`Gtap6`: the base and
the closure), the recipe (`gtap6_path`: the shock applied in steps) and the
shock. You write the shock as in a GEMPACK command file: a variable, a cell
and a percent change. Here ROW cuts by 10 % its import tariff power `tms` on
food from the EU:

```python
from equilibria.gtap6 import ClosureConfig, Exercise, Gtap6, gtap6_path, results, shock

closure = ClosureConfig.std()  # GTAP's standard closure
ex = Exercise(
    Gtap6(dataset=data, closure=closure),
    gtap6_path(),
    shock=shock({"tms": {("Food", "EU_28", "ROW"): -10.0}}, data, closure),
)
ex.run()
r = results(ex)
print(r.summary.round(4))
#               EV       u    qgdp  qxwreg  qiwreg
# REG
# USA   -1807.0015 -0.0119  0.0009  0.1320 -0.1776
# EU_28  9448.0580  0.0591 -0.0122 -0.0870  0.1351
# ROW   -3352.6028 -0.0091  0.0152  0.2953  0.2369
```

`shock` checks the shock before it runs: an unknown variable, or a cell the
closure leaves endogenous, is a `ValueError` that names it (for example
`qo(Food,USA) is not exogenous in the std closure`).

The summary has one row per region: `EV` (equivalent variation, US$ million),
`u` (per capita utility), `qgdp` (real GDP) and `qxwreg`/`qiwreg` (merchandise
export and import volume), all % changes except `EV`. Every GEMPACK variable is
in `r.tables`, indexed by its sets in the TABLO's order:

```python
print(r.tables["qxs"].loc["Food"].round(4))  # food exports, source x destination
#                  pct
# REG   REG
# USA   USA    -0.4351
#       EU_28   3.9713
#       ROW    -6.2337
# EU_28 USA    -3.5406
#       EU_28   0.7778
#       ROW    52.6229
# ROW   USA     0.6568
#       EU_28   5.1313
#       ROW    -5.2024
```

EU food sold in ROW grows by 53 %. The column is `pct` for percent changes and
`change` for ordinary changes (`EV`, the welfare decomposition).

## Step 3: The steps, and how to make it faster

GTAP 6.2 is solved in levels, but three of its rows are Divisia indices
(`pfactwld`, the real wage `pfactreal`, `psave`), so the shock is walked in
steps (`gtap6_path(steps=4)` by default), like GEMSIM. A path of K steps
leaves a small error in the sums along the path. By default `results` runs a
second path of 2K steps and combines the two (Richardson extrapolation), which
is what GEMSIM's own extrapolation does. These are the numbers that match
GEMSIM.

If you need speed more than the last digits, read the one path:

```python
one = results(ex, richardson=False)
print(round(float((one.tables["qiw"] - r.tables["qiw"]).abs().max().iloc[0]), 4))
print(round(float((one.tables["EV_ALT"] - r.tables["EV_ALT"]).abs().max().iloc[0]), 1))
# 0.006
# 32.1
```

The levels of the model are the same on any path; what moves is what is summed
along the path. Measured over the 20 recorded runs on 3x3 and 10x7 (GTAP 10A,
re-measured 2026-12-21), one path of 4 steps stays within 1.1e-4 points of the
reference in every percent cell (worst 9.7e-5) except in the four tariff runs,
where import volumes such as `qiw` are up to 7e-3 points off (worst 7.1e-3) and the welfare decomposition (`EV_ALT`, `CNT*`) about 32 US$
million (3x3, the difference printed above). `results(ex)` costs one more path
(on 3x3, 1.7 s instead of 0.9 s).

## Step 4: Change the closure

Two closures are validated against GEMSIM: `std`, and `unemp`, where the real
wage of unskilled labour in EU_28 is fixed and its employment adjusts:

```python
u = Exercise(
    Gtap6(dataset=data, closure=ClosureConfig.unemp()),
    gtap6_path(),
    shock=shock({"tms": {("Food", "EU_28", "ROW"): -10.0}}, data, "unemp"),
)
u.run()
ru = results(u)
print(ru.tables["qo"].loc[("UnSkLab", "EU_28")].round(4))
print(ru.summary.loc["EU_28", "EV"].round(1))
# pct    0.2051
# Name: (UnSkLab, EU_28), dtype: float64
# 17735.4
```

Unskilled employment in EU_28 grows by 0.21 %, and EU_28's welfare gain rises
from 9,448 to 17,735 US$ million. Other closures (swaps) are not offered yet:
only these two are checked against GEMSIM.

The solve runs on Pyomo by default. `Gtap6(..., backend="family")` runs the
same model as JAX arrays, with no Pyomo model: it matches Pyomo within 1e-9 in
every cell and is the way to run `gtap6_20x41`, which is past the 3-minute cap on
Pyomo (ADR-0014).

<!-- fragmento -->
```python
fast = Gtap6(dataset="gtap6_20x41", closure=ClosureConfig.std(), backend="family")
```

## Step 5: Check that it replicates GEMSIM

The step-2 shock is one of the recorded runs (`tariff_std`). `replicate` runs a
recorded run (its closure and shock from GEMSIM's command file) and compares
every cell of every variable with GEMSIM's, at the tolerance of the parity
tests (1e-4 points for percent changes, 1e-5 relative for updated values):

```python
from equilibria.gtap6 import experiments, replicate

print(experiments("gtap6_3x3"))
gaps = replicate("gtap6_3x3", "tariff_std")
print(gaps.over_tolerance())  # every cell within the tolerance
# ['endow_std', 'endow_unemp', 'exptax_std', 'exptax_unemp', 'numeraire_std', 'numeraire_unemp', 'prod_std', 'prod_unemp', 'tariff_std', 'tariff_unemp']
# []
```

The 20 recorded runs, with the worst cell of each, are in
{doc}`gtap6_parity_matrix`.
