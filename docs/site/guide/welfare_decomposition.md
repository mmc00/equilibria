# Welfare: regional EV and its decomposition

GTAP reports welfare as the equivalent variation (EV) of each regional
household. equilibria gives you two things:

- **The regional EV** (`regional_ev`), computed on the solved block model.
  This is the number to read after a shock.
- **Its decomposition** (`welfare_decomposition`): how much of that EV comes from
  taxes, endowments, technology, population, the terms of trade and the
  investment-saving prices, with GEMPACK's formulas (`gtapv7.tab` §11-5). It is
  what RunGTAP shows as the welfare decomposition and writes to `decomp.har`.

## Regional EV

GTAP defines EV in `gtapv7.tab` §11: the income that, at the prices before
the shock, reaches the utility after it, minus the income before. In levels
that is the model's own household block (`eq_yc` … `eq_u`) solved with the
prices of the `check` period, utility fixed at its `shock` value and income
free. `regional_ev` does exactly that and leaves the model as it was:

```python
from equilibria.gtap import (
    GTAP, ClosureConfig, Exercise, gtap_static, load, regional_ev,
)

# The model of the GTAP quickstart: +10 % on the tariff power of one route.
params = load("nus333")
closure = ClosureConfig.gtap_default()  # the RunGTAP default closure
ex = Exercise(
    GTAP(params, closure, residual_region="ROW"),
    gtap_static("gtap", solve_check=True),
    shock={"imptx": {("USA", "MFG", "ROW"): 10.0}},
)
ex.run()
m = ex.model.pyomo

print(regional_ev(m))  # in units of regy
# {'USA': -0.1243..., 'ROW': 0.1059...}
```

By default it reads `period="shock"` at the prices of `ref="check"`. The
model's `regy` is in the scaled units of the benchmark, so divide by
`regy[r, "check"]` for EV as a share of income.

`tests/templates/gtap/test_nus333_ev_regional.py` checks it against
GEMPACK's EV (Gragg) on five exercises of the Burfisher book (TBL62A, TBL45A,
TBL45C, TBL63A, ME7A), within 0.1 % of income, and checks that EV is zero
when nothing is shocked.

## The decomposition

The contributions add up along the shock, so solve it in steps and let a
`WelfarePath` watch them:

```python
from equilibria.gtap import WelfarePath, welfare_decomposition

path = WelfarePath()
ex = Exercise(
    GTAP(params, closure, residual_region="ROW"),
    gtap_static("gtap", solve_check=True, shock_steps=(0.25, 0.5, 0.75, 1.0)),
    shock={"imptx": {("USA", "MFG", "ROW"): 10.0}},
    camera=path,
)
ex.run()
d = welfare_decomposition(ex, path)

columns = ["allocative", "terms_of_trade", "investment_saving", "EV", "residual"]
print(d.summary[columns].round(6).to_string())
#      allocative  terms_of_trade  investment_saving        EV  residual
# REG
# USA   -0.008627       -0.079001          -0.036725 -0.124377 -0.000023
# ROW   -0.006513        0.076756           0.035695  0.105939  0.000001
print(d.taxes[["contax", "xtax", "mtax"]].round(6).to_string())
#        contax      xtax      mtax
# REG
# USA -0.004067 -0.000739 -0.003454
# ROW  0.002878 -0.001371 -0.013520
```

The USA lose mostly because the world pays less for what they sell (terms of trade).
ROW gains there what the USA lose, but its new tariff makes it buy less of what it was
already taxing (`mtax`), and that waste eats part of the gain.

`backend="family"` gives the same numbers. `d.to_har("decomp.har")` writes the tables for
ViewHAR, in US$ million.

### What each column is

| Column | GEMPACK (`decomp.har`, header `A`) | What it adds up along the path |
|---|---|---|
| `allocative` | `alloc_A1` | each tax wedge times the change of the quantity it taxes; `d.taxes` splits it by tax (header `A2`) |
| `endowment` | `ENDWB1` | what factors earn times the change in their supply, minus the depreciation of new capital |
| `technology` | `tech_C1` | the value of the flow a technical change makes cheaper times that change; `d.technology` splits it by type (header `C1`) |
| `population` | `pop_D1` | income times population growth |
| `terms_of_trade` | `tot_E1` | the value of exports times their price change, minus the same for imports |
| `investment_saving` | `IS_F1` | net investment times the change of its price, minus the same for saving |
| `EV` | | `regional_ev` |
| `residual` | | the EV minus the six columns |

Prices are measured against the price of world trade (`pxwwld`), and quantities per
person. Every term is in dollars of EV: a dollar of income at the prices of each step is
turned into one at the prices before the shock (GEMPACK's `EVSCALFACT`).

### How many steps

`welfare_decomposition(ex)`, with no path, uses only the two ends of the shock. The six
columns are added up on their own and never adjusted to match the EV, so `residual` tells
how good the path is. It falls with the square of the steps: four divide it by 16. In the
run above it goes from 0.3 % of the USA's EV to 0.02 %.

### How it compares with GEMPACK

Measured on 2026-12-30 with four steps against GEMPACK's Gragg 8-16-32, on every cell of
the headers `A`, `A2` and `C1` and as a share of the region's income:

| Runs | Worst cell |
|---|---|
| 34 exercises of the Burfisher book (`nus333`) | 2.8e-5 (TBL65B, investment-saving) |
| +10 % on every tariff, bases of 3x3, 3x4, 5x5, 10x7 and 15x10 | 4.2e-6 |

`tests/gtap/test_welfare_decomposition.py` holds every cell to 4e-5 of income. Pyomo gives
the same gaps as JAX on the 34 exercises and on 3x3, 3x4 and 5x5.

GTAP 6.2 and GTAPCOUR already give theirs in `results()`, as GEMPACK's `EV_ALT` and `CNT*`
variables. Their worst cells are 1.2e-8 of income (20 runs) and 4.6e-7 (29 runs), and
`replicate(...).over_tolerance()` holds them to 1e-7 and 1e-6.

### What it does not cover

- The closure `capFixDp`: the saving share moves there, and GEMPACK's preference effect
  (`pref_G1`) is not computed. It raises an error.
- GEMPACK's fixed investment shares (`RORDELTA = 0`). `capFix` is another closure: it fixes
  foreign savings, not each region's share of world investment, so the solution itself
  differs, and the split with it. On the +10 % tariff run the worst cell is 7e-5 to 2.7e-4 of
  income away from GEMPACK's fixed-share run. In 3x3 the EV of the USA is -296 US$ million
  against -2,053. Compare with GEMPACK under `capFlex`.
- A Johansen run: one linear step has no path. It raises an error too.
- The detail by commodity and by factor of `decomp.har`.

## Shadow demand system (gtapv7.tab §11 port)

For shocks under **non-default closures** — most notably `capFix` with the
`swap dpsave(r) = del_tbalry(r)` recipe used to fix the trade-balance /
world-income ratio — the EV depends on `dpsave`, which shifts preferences.
RunGTAP computes it with an auxiliary *shadow demand system* (gtapv7.tab
section 11).

Equilibria ports this shadow system to Python in
`src/equilibria/templates/gtap/welfare_shadow.py`. It exposes a single
function `integrate(...)` that solves the chain

```
E_qpev → E_ueprivev → E_dpavev → E_uelasev → E_ypev/E_ygev/E_ysaveev → E_yev → E_EV
```

step-by-step under one of four integrators:

| Method | Order | Use case |
|---|---|---|
| `euler` (default, N=25) | O(h) | **Recommended for RunGTAP parity** — calibrated to GEMPACK's Gragg-8-16-32 discretisation |
| `midpoint` | O(h²) | RK2 alternative; diverges from RunGTAP by ~2% at high N |
| `gragg` | O(h²) leapfrog | Gragg modified midpoint, single ladder |
| `bulirsch_stoer` | O(h^2k) | Gragg + Richardson on a ladder (academic reference; converges to the asymptotic ODE fixed point, **not** to RunGTAP's discrete answer) |

### Inputs

`integrate(base, u_pct=..., dpsave_pct=...)` takes a `ShadowBaseline` for one
region (its private, government and saving expenditure, income, and the
per-commodity `VPP`, `INCPAR` and `ALPHA` of the benchmark) plus the
cumulative percentage changes of utility `u` and of `dpsave`, and returns the
EV in USD millions. The worked example,
`scripts/gtap/rungtap_compare/verify_shadow_integrator.py`, reads those
benchmark values from a RunGTAP export (`basedata.xls`, in the git-ignored
`notes/tmp/rungtap_compare/nus333/rungtap/`) that is not shipped with the
repository, so it runs only where that export exists.

## RunGTAP parity validation of the shadow integrator (NUS333 + 9x10)

Measured on 2026-05-20 (PR #10) and not re-measured since; the regional EV
above has its own, newer test against GEMPACK. Both datasets run under capFix closure; RunGTAP gets the swap
`dpsave(r)=del_tbalry(r)` for all non-residual regions, equilibria uses
`GTAPClosureConfig(savf_flag='capFix')`. Shock: 10% uniform `tm_pct`.

### NUS333 (2 regions × 3 sectors, residual=ROW)

| Variable | equilibria | RunGTAP | gap |
|---|---:|---:|---:|
| u USA %Δ | +0.1649% | +0.1725% | 0.008 pp |
| u ROW %Δ | -0.8199% | -0.8308% | 0.011 pp |
| **EV USA ($M)** | +14,888 | +14,933 | **-0.30%** |
| **EV ROW ($M)** | -306,987 | -308,210 | **-0.40%** |

### 9x10 (10 regions × 10 commodities, residual=NAmerica)

Per-region EV via `welfare_shadow.integrate()`:

| Region | equilibria | RunGTAP | gap | dpsave |
|---|---:|---:|---:|---:|
| Oceania | -8,529 | -8,556 | -0.32% | -1.27 |
| EastAsia | -86,648 | -86,942 | -0.34% | -1.24 |
| SEAsia | -24,141 | -24,593 | **-1.84%** | -14.23 |
| SouthAsia | -12,189 | -12,221 | -0.26% | +0.84 |
| NAmerica (residual) | -4,555 | -4,555 | -0.01% | 0.00 |
| LatinAmer | -22,464 | -22,521 | -0.25% | +2.99 |
| EU_28 | -81,358 | -85,873 | **-5.26%** | -25.99 |
| MENA | -47,377 | -47,667 | -0.61% | +1.32 |
| SSA | -13,572 | -13,634 | -0.45% | +1.51 |
| RestofWorld | -49,663 | -50,042 | -0.76% | -2.95 |
| **WORLD** | **-350,497** | **-356,605** | **-1.71%** | |

### Summary

| Metric | NUS333 | 9x10 |
|---|---:|---:|
| Avg per-region `u` gap | 0.010 pp | 0.114 pp |
| EV WORLD gap | 0.35% | 1.71% |
| Regions with EV gap <1% | 2/2 | 8/10 |
| cgebox tolerance | 5% | 5% |

The two outlier regions in 9x10 (SEAsia, EU_28) have extreme `|dpsave|`
(>14% and >26% respectively) — the linear-trajectory approximation in the
shadow integrator degrades when the closure absorbs very large
trade-balance imbalances. The remaining 8 regions reproduce RunGTAP
welfare to within 1% — well inside the cgebox-tolerated 5% residual band.

The scripts are in `scripts/gtap/rungtap_compare/` (`verify_shadow_*.py`,
`compare_*_report.py`); the comparisons they wrote (`comparison*.md`) are
archived in `docs/archive/findings/rungtap_compare/`.

## References

- Huff, K.M. and T.W. Hertel (1996), "Decomposing Welfare Changes in the GTAP Model," GTAP Technical Paper 5.
- Hertel, T.W. (1997), *Global Trade Analysis: Modeling and Applications*, Cambridge University Press, Chapter 3.
- gtapv7.tab section 11 (Equivalent Variation), in the GTAPv7 tablo source distributed with RunGTAP 3.75.
- McDougall, R.A. (2003), "A New Regional Household Demand System for GTAP," GTAP Technical Paper 20.
