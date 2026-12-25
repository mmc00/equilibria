# GTAPCOUR: your own shock with Cournot oligopoly

The `gtapcour` template is RunGTAP's GTAPCOUR: GTAP 6.1 with a Cournot
oligopoly, increasing returns to scale and entry of firms, written in levels on
the blocks of {doc}`gtap6_quickstart`. Its results match GEMPACK's in every
percent cell and updated value of the 17 recorded runs
({doc}`gtapcour_parity_matrix`).

This guide covers:

1. Loading the base.
2. Running your own shock and reading the results.
3. Changing the closure: entry of firms or a fixed number of firms.
4. The steps, and checking that the model replicates GEMPACK.

Everything comes from one place, the door `equilibria.gtapcour`
({doc}`../api/gtapcour`).

## Prerequisites

```bash
pip install "equilibria[family]"   # JAX, which the examples use; plain `equilibria` is Pyomo only
conda install -c conda-forge pymumps   # the sparse solver GTAPCOUR uses
```

Without PyMUMPS the runs fall back to scipy's direct LU, which is fine for this
base but may not finish on a large one; `pip` cannot install MUMPS (see
{doc}`installation`, also for Windows).

The base `gtapcour_28x3` ships inside the package. The recorded GEMPACK runs
(Step 4) live in the repository's `data/gtapcour/` folder, so Step 4's
`replicate` needs a checkout of the repository.

## Step 1: Load the base

```python
from equilibria.gtapcour import load

data = load("gtapcour_28x3")
print("Regions:        ", data.base.reg)
print("Goods:          ", len(data.base.trad))
print("Oligopoly goods:", len(data.olig), data.olig[:5])
# Regions:         ('MOR', 'EU', 'ROW')
# Goods:           28
# Oligopoly goods: 15 ('mtp', 'vof', 'drp', 'sgp', 'ofp')
```

The base is RunGTAP's Morocco-EU aggregation: 3 regions and 28 goods, 15 of them
produced by Cournot oligopolies (`OLIG` in `default.prm`). `load` also takes
the path of any folder with a GTAPCOUR base (`basedata.har`, `sets.har`,
`default.prm` with `OLIG`, and the `CVR` and `SCAL` headers).

`load` stops with an error that names the cell when the data are wrong. It makes the checks
of a GTAP 6 base ({doc}`gtap6_quickstart`, Step 1), and `CVR` and `SCAL` must be over the
goods that `OLIG` marks, in their order.

(sam-gtapcour)=
## The SAM behind it

The base has the flows of GTAP 6, so its SAM is made the same way ({ref}`where each cell comes
from <sam-gtap6>`). This is Morocco in `gtapcour_28x3`. The row receives and the column pays, in percent of GDP ({doc}`sam_accounts` explains how
to read it and compares it with the other models).

```{raw} html
:file: ../../assets/sam/gtapcour.svg
```

Each arrow follows the money, and its number is the flow in percent of GDP. A faded box is an
account this model does not have. The drawing leaves out transfers, interest, stocks
and margins; the table below has every flow.

<!-- sam:gtapcour -->

| receives ↓ pays → | ACT | COM | FAC | REG | HHD | GOV | TAX | INV | ROW | Total |
|---|---|---|---|---|---|---|---|---|---|---|
| **ACT** activities: `PROD_COMM` |  | 212.0 |  |  |  |  |  |  |  | 212.0 |
| **COM** commodities: `TRAD_COMM` | 121.8 |  |  |  | 66.0 | 17.2 |  | 19.4 | 25.4 | 249.8 |
| **FAC** factors: `ENDW_COMM` | 90.2 |  |  |  |  |  |  |  |  | 90.2 |
| **REG** regional household: `REG` |  |  | 80.2 |  |  |  | 9.8 |  |  | 89.9 |
| **HHD** households: `VDPA`, `VIPA` |  |  |  | 66.0 |  |  |  |  |  | 66.0 |
| **GOV** government: `VDGA`, `VIGA` |  |  |  | 17.2 |  |  |  |  |  | 17.2 |
| **TAX** taxes: two prices of a flow |  | 9.8 |  |  |  |  |  |  |  | 9.8 |
| **INV** saving and investment: `CGDS`, `SAVE`, `VDEP` |  |  | 10.1 | 6.7 |  |  |  |  | 2.6 | 19.4 |
| **ROW** rest of the world: the other regions |  | 28.0 |  |  |  |  |  |  |  | 28.0 |
| **Total** | 212.0 | 249.8 | 90.2 | 89.9 | 66.0 | 17.2 | 9.8 | 19.4 | 28.0 |  |

<!-- /sam -->

What to look at:

- **The oligopoly adds no account.** There is no row for its profits: `SCAL` says how much of
  the costs of a firm is fixed, and `CVR` how firms react to each other. They are parameters
  over the oligopoly goods, not flows.
- **All the taxes are on goods here.** The base has none on production or on factors for
  Morocco, so TAX receives only from COM.
- **Trade weighs more than in the United States**: compare the row and the column ROW with
  {ref}`the GTAP 6.2 one <sam-gtap6>`.

`load` makes the checks of a GTAP 6 base plus the ones of `OLIG`, `CVR` and `SCAL` (Step 1).
`equilibria doctor gtapcour DATA` then solves the model on the data and checks the
calibration, a tariff shock, Walras' law and homogeneity ({doc}`sam_accounts` has the
limits).

## Step 2: Your own shock

Morocco halves its import tariff power `tms` on textiles (`txt`) from the EU:

```python
from equilibria.gtapcour import ClosureConfig, Exercise, Gtapcour, gtapcour_path, results, shock

closure = ClosureConfig.enfenr()  # entry of firms, full employment, no tax rule
ex = Exercise(
    Gtapcour(dataset=data, closure=closure, backend="family"),  # JAX; omit for Pyomo
    gtapcour_path(),
    shock=shock({"tms": {("txt", "EU", "MOR"): -50.0}}, data, closure),
)
ex.run()
r = results(ex)
print(r.summary.round(4))
#            EV       u    qgdp   qxwreg   qiwreg
# REG
# MOR   30.0277  0.0873  0.2159  11.4421  12.0597
# EU   141.5745  0.0020 -0.0005   0.0282   0.0346
# ROW -203.5097 -0.0011 -0.0003  -0.0042  -0.0118
```

`shock` checks the shock before it runs: an unknown variable, a label that is
not in its set, a cell the closure leaves endogenous, or a shock GTAPCOUR's
levels rows do not hold for (`oscale`, `mkupslack`, an output shifter on an
oligopoly sector) is a `ValueError` that names it. The summary has one row per region: `EV` (US$ million), `u` (per
capita utility), `qgdp` (real GDP), `qxwreg`/`qiwreg` (merchandise export and
import volume), % changes except `EV`. Every GEMPACK variable is in `r.tables`,
the Cournot ones over the oligopoly goods:

```python
print(r.tables["qxs"].loc[("txt", "EU", "MOR")].round(4))  # EU textiles sold in MOR
print(r.tables["firms"].loc["txt"].round(4))               # textile firms, by region
# pct    73.1593
# Name: (txt, EU, MOR), dtype: float64
#          pct
# REG
# MOR -16.1527
# EU    0.5656
# ROW  -0.0454
```

EU textiles sold in Morocco grow by 73 %, and about one Moroccan textile firm
in six leaves the market; Morocco's welfare still rises (EV +30).

## Step 3: Entry of firms or a fixed number of firms

A closure name is three switches: `en`/`ne` (firms enter and exit, or their
number is fixed), `fe`/`un` (full employment, or unemployment of unskilled
labour in MOR at a fixed real wage) and `nr`/`tr` (no tax-revenue rule, or a
fixed tax-revenue ratio). The six combinations GEMPACK was run with are
`ClosureConfig.enfenr()`, `enfetr()`, `enuntr()`, `nefenr()`, `nefetr()` and
`neuntr()`. With the number of firms fixed, the same shock:

```python
ne = Exercise(
    Gtapcour(dataset=data, closure=ClosureConfig.nefenr(), backend="family"),
    gtapcour_path(),
    shock=shock({"tms": {("txt", "EU", "MOR"): -50.0}}, data, "nefenr"),
)
ne.run()
rn = results(ne, richardson=False)  # one path: faster, see Step 4
print(rn.tables["firms"].loc[("txt", "MOR"), "pct"])
print(round(float(rn.summary.loc["MOR", "EV"]), 1))
# 0.0
# -145.4
```

No firm leaves, and Morocco's welfare now falls (EV -145 instead of +30):
in this model, whether firms can enter and exit changes the sign of the
tariff cut's welfare effect.

## Step 4: The steps, and checking against GEMPACK

The shock is walked in steps (`gtapcour_path(steps=4)` by default), as GEMPACK
does. By default `results` runs a second path of twice the steps and combines
the two (Richardson extrapolation): these are the numbers that match GEMPACK.
`results(ex, richardson=False)` reads the one path without running the
second (on the Step-2 shock with JAX: about 13 s for the run, compilation
included, plus 6 s for the second path; on Pyomo, 22 s plus 46 s). On that shock the one path moves `EV` by only 0.004 US$ million,
but the indices summed along the path move more: `qiw(txt,MOR)` by 0.49 points
and the welfare decomposition (`EV_ALT`, `CNT*`) by about 5 US$ million. Large shocks need more steps for the same precision: the parity
tests walk the free-trade-area runs (`ft...`) in 8 and 16 steps on Pyomo and 16
and 32 on JAX (`gtapcour_path(steps=8)`).

The examples run on JAX (`backend="family"`). Without it the solve runs on
Pyomo, the default: the same model, matching JAX within 1e-9 in every cell and
printing the same numbers, but about six times slower.

`replicate` runs a recorded GEMPACK run (its closure and shock from the Command
file) and compares every cell with GEMPACK's, at the tolerance of the parity
tests:

```python
from equilibria.gtapcour import experiments, replicate

print(len(experiments("gtapcour_28x3")))
gaps = replicate("gtapcour_28x3", "endow_enfenr", backend="family")  # JAX: seconds
print(gaps.over_tolerance())  # every cell within the tolerance
# 17
# []
```

The 17 recorded runs, with the worst cell of each, are in
{doc}`gtapcour_parity_matrix`.
