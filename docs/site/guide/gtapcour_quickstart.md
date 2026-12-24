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
