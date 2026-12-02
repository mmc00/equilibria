# GTAP 6.2 against GEMSIM: measurement (Task 10, no tolerance)

Measured at **9e5b2fc5** (clean tree), 2026-12-02, on the maintainer's Mac,
one run at a time, each under a 5-minute and 4 GB cap. Datasets gtap6_3x3
and gtap6_10x7, 5 shocks x 2 closures each. gtap6_20x41 is not solved
here (Decision 10): its size is at the end.

Default (in parity): the shock walked in K = 2 and K = 4 step periods,
Richardson over the two. Every one of the 234 sl4dump.har variables is
compared (2176 cells on 3x3, 22536 on 10x7); cells whose base data is 0 are
excluded and counted: 95 on 3x3 (pfe/qfe 24, pmes/qoes 15,
pva/qva 3, qtmfsd 11), 676 on 10x7 (pfe/qfe 133,
pmes/qoes 112, qtmfsd 88, and 7 each for the zero-by-zero cells of
pgd qgd pgm qgm pfd qfd pfm qfm pg qg pva qva pf qf).

Columns: worst percentage-point gap and worst relative level gap over the
percent variables (levels and Divisia reports); worst relative gap of a
(change) variable against its level; worst absolute gap (million USD) and
worst relative gap (to the variable's largest reference cell) of a
(linear,change) variable; worst relative gap of an updated.har value.
Fisher: the end-point variant (one solve, the three in-solve Divisia rows as
Fisher indices; Decision 1), its worst point gap over the levels variables, and
over the Divisia reports, which it can only take in one trapezoid step. Time
and memory are for the whole measurement of a run (K = 2, K = 4 and Fisher).

| run | pct+div pts | rel | chg rel (cell) | lin abs (cell) | lin rel | updated.har | Fisher lvl pts | Fisher 1-step div pts | s | GB |
|---|---|---|---|---|---|---|---|---|---|---|
| 3x3/numeraire_std | -9.66e-07 qxs(Mnfcs,USA,EU_28) | -9.7e-09 | -5.0e-08 DTBALi(Svces,EU_28) | 1.5e-02 EV_ALT(EU_28) | 1.0e+00 | 3.9e-07 | -9.7e-07 qxs(Mnfcs,USA,EU_28) | 5.0e-07 | 4 | 0.18 |
| 3x3/numeraire_unemp | -7.04e-07 qxs(Mnfcs,USA,EU_28) | -7.0e-09 | -8.4e-08 DTBALi(Svces,EU_28) | 1.7e-02 EV_ALT(EU_28) | -1.0e+00 | 3.9e-07 | -7.0e-07 qxs(Mnfcs,USA,EU_28) | 6.5e-07 | 4 | 0.18 |
| 3x3/tariff_std | 9.60e-06 qxs(Food,EU_28,ROW) | 7.6e-08 | 5.6e-07 DTBALi(Food,ROW) | -3.7e-02 EV_ALT(ROW) | -2.4e-05 | 5.4e-07 | 9.6e-06 qtmfsd(Svces,Food,EU_28,ROW) | 8.6e-02 | 4 | 0.18 |
| 3x3/tariff_unemp | 9.85e-06 valuewu(Food) | 9.9e-08 | -1.8e-06 del_taxrexp(EU_28) | -2.8e-02 WEV_ALT() | -2.2e-05 | -4.6e-07 | 9.8e-06 valuewu(Food) | 8.6e-02 | 4 | 0.17 |
| 3x3/prod_std | 1.59e-06 qxs(Food,EU_28,USA) | 1.7e-08 | 3.1e-07 DTBALi(Mnfcs,EU_28) | -2.0e-02 WEV_ALT() | -8.7e-06 | -3.6e-07 | -2.3e-05 ppriv(USA) | -4.2e-04 | 4 | 0.18 |
| 3x3/prod_unemp | -1.46e-06 qxs(Svces,ROW,USA) | -1.4e-08 | 1.3e-07 DTBALi(Svces,USA) | 2.9e-02 WEV_ALT() | 8.5e-06 | 4.3e-07 | 2.3e-05 pfactreal(SkLab,USA) | -4.2e-04 | 4 | 0.18 |
| 3x3/endow_std | -1.68e-06 qxs(Mnfcs,USA,EU_28) | -1.7e-08 | 9.3e-07 DTBALi(Mnfcs,ROW) | -7.0e-02 CNTalleffr(EU_28) | 2.3e-05 | -4.7e-07 | 7.7e-05 psave(USA) | -9.8e-05 | 4 | 0.18 |
| 3x3/endow_unemp | 6.66e-06 qxs(Mnfcs,EU_28,USA) | 6.4e-08 | 1.1e-05 DTBALi(Mnfcs,EU_28) | -7.2e-02 EV_ALT(EU_28) | -2.3e-05 | 3.8e-07 | 5.8e-05 psave(USA) | 8.0e-05 | 4 | 0.17 |
| 3x3/exptax_std | -2.12e-06 qxs(Mnfcs,USA,EU_28) | -1.9e-08 | 9.6e-08 DTBALi(Mnfcs,USA) | -9.3e-03 CNTqimisr(Mnfcs,USA,EU_28) | -1.5e-05 | 4.8e-07 | -2.1e-06 qxs(Mnfcs,USA,EU_28) | 1.7e-03 | 4 | 0.18 |
| 3x3/exptax_unemp | 3.98e-07 qtmfsd(Svces,Mnfcs,ROW,EU_28) | 4.0e-09 | -1.0e-07 del_taxrexp(USA) | -7.9e-03 CNTqimisr(Mnfcs,USA,EU_28) | -1.3e-05 | 4.3e-07 | 4.0e-07 qxs(Mnfcs,ROW,EU_28) | 1.7e-03 | 4 | 0.17 |
| 10x7/numeraire_std | -1.73e-06 qtmfsd(Svces,Energy,IND,JPN) | -1.7e-08 | -3.3e-07 DTBAL(USA) | 1.8e-02 EV_ALT(EU_28) | -1.0e+00 | -4.1e-07 | -1.7e-06 qxs(Energy,IND,JPN) | -8.9e-07 | 28 | 0.75 |
| 10x7/numeraire_unemp | 1.68e-06 qtmfsd(Svces,Energy,CHN,ROW) | 1.7e-08 | -4.1e-07 DTBAL(ROW) | 2.4e-02 EV_ALT(EU_28) | -1.0e+00 | -4.1e-07 | 1.7e-06 qxs(Energy,CHN,ROW) | 1.3e-06 | 27 | 0.79 |
| 10x7/tariff_std | 1.07e-05 qtmfsd(Svces,FoodProc,EU_28,JPN) | 6.9e-08 | -2.3e-05 del_taxrexp(ROW) | -3.4e-03 EV_ALT(JPN) | 1.6e-05 | 4.8e-07 | 1.1e-05 qtmfsd(Svces,FoodProc,EU_28,JPN) | 1.1e-01 | 32 | 0.79 |
| 10x7/tariff_unemp | 1.67e-05 qtmfsd(Svces,FoodProc,EU_28,JPN) | 1.1e-07 | 4.2e-03 del_taxrexp(ROW) | -3.7e-03 EV_ALT(JPN) | -1.4e-05 | -5.4e-07 | 1.7e-05 qxs(FoodProc,EU_28,JPN) | 1.1e-01 | 30 | 0.79 |
| 10x7/prod_std | 2.87e-06 pfactreal(Land,USA) | 3.0e-08 | -1.3e-05 del_taxrexp(SSA) | -2.9e-02 CNTalleffr(ROW) | -2.1e-05 | -5.0e-07 | 1.1e-05 pfactreal(Land,USA) | -7.8e-04 | 28 | 0.66 |
| 10x7/prod_unemp | -1.59e-06 qxs(Textiles,USA,IND) | -1.8e-08 | 1.7e-05 del_taxrexp(EU_28) | -3.5e-02 WEV_ALT() | -1.5e-05 | -4.1e-07 | -8.6e-06 ppriv(USA) | -7.8e-04 | 28 | 0.79 |
| 10x7/endow_std | 1.93e-06 qxs(Energy,EU_28,JPN) | 1.8e-08 | -4.3e-05 del_taxrexp(CHN) | -1.4e-01 WEV_ALT() | -4.9e-05 | 5.9e-07 | 7.7e-05 psave(CHN) | 2.8e-04 | 30 | 0.71 |
| 10x7/endow_unemp | 1.80e-06 qfm(FoodProc,cgds,EU_28) | 1.8e-08 | -8.3e-05 del_taxrexp(SSA) | -5.5e-02 EV_ALT(EU_28) | -6.1e-05 | -5.1e-07 | 5.8e-05 psave(JPN) | 2.0e-04 | 37 | 0.59 |
| 10x7/exptax_std | -6.14e-07 qxs(Manuf,USA,EU_28) | -5.4e-09 | -1.4e-07 del_taxrexp(USA) | -4.5e-03 CNTqimisr(Manuf,USA,EU_28) | -1.2e-05 | 4.4e-07 | -6.1e-07 qxs(Manuf,USA,EU_28) | 1.4e-03 | 32 | 0.68 |
| 10x7/exptax_unemp | 5.32e-07 qxs(Manuf,USA,EU_28) | 4.7e-09 | 3.0e-07 del_taxrout(EU_28) | -8.1e-03 CNTqimisr(Manuf,USA,EU_28) | -2.2e-05 | 4.1e-07 | 5.3e-07 qxs(Manuf,USA,EU_28) | 1.4e-03 | 29 | 0.78 |

Notes, measurements only (no cross-injection has been run on the template's
gaps yet, so nothing here explains a gap):

- In the numeraire runs every linear change is 0 in ours and about 1e-2
  million USD in GEMSIM's sl4dump.har (EV_ALT, CNTalleffr): the
  relative column is then 1.0 by construction.
- The del_taxrexp relative gaps (up to 8.3e-5) are on levels near 0
  (regions with no export taxes); their worst absolute gap is 4.6e-10 (2.3e-9
  over every ``del_*`` ratio).
- Before 9e5b2fc5 the 10x7 numeraire runs missed by 0.88 and 1.08 points on
  qxs(Rice,CHN,CHN): IPOPT's absolute tolerance left that flow (VXMD = 2e-6)
  2.7 % off in one step. Rows are now scaled by their own size in the solve.

## gtap6_20x41: size, not solved

Built (single-period model, no solve) under the caps: 527 127 variables,
**384 195 rows = free cells (square), 1 463 219 Jacobian nonzeros**, 13 s and
0.82 GB to build. One K = 4 exercise (6 reflected periods) peaked at 0.16 GB on
3x3 (1 018 rows) and 0.56 GB on 10x7 (12 018 rows), about 37 KB per
single-period row: on 20x41 that is about **14 GB for the K = 4 exercise, 11 GB
for K = 2, before MUMPS fill-in**; the solves took about 1.9 s per period on
10x7, so 20x41 is estimated at 20 to 40 minutes per run (K = 2, K = 4 and
Fisher) and 3.5 to 7 hours for its 10 runs. Not solved: the homelab is the
maintainer's to arrange.

## Cross-injection (gempack-to-blocks step 8, no tolerance)

Run at **ea0ab115** (clean tree), 2026-12-02, one process at a time, each
under 10 minutes and 2.2 GB. Four runs on the four steps the skill asks for
(the worst run of each dataset, 3x3 and 10x7 tariff_unemp, plus 3x3
endow_unemp and numeraire_std); the emulator also on every 3x3 run and on
10x7 numeraire_std. gtap6_20x41 is not solved. The emulator is
`scripts/gtap6_tablo/tablo_emulator.py` (test:
`tests/scripts/test_gtap6_tablo_emulator.py`); the drivers of (a), (b) and (c)
are scratch scripts that call it and the template, as described below.

### The emulator

It reads `gtap.tab` itself and solves the **uncondensed** system (210
equations, 243 variables; the 9 variables `gtap.sti` omits held exogenous at
0: the 53 substitutions are exact eliminations of a linear system). The run is
an ODE in the shock parameter: the state is the log of every percent
variable's level (`(change)` and `(linear,change)`: their sum) and the updated
data (a product Update is `d ln V = sum x/100`, a `(change)` Update `dV =
expr`), the Formulas are recomputed at every evaluation, Gragg's midpoint is
extrapolated in 1/N^2 from 4-6-8 and from 8-12-16. Zero divided by zero is 0
(GEMSIM's console on 10x7): 14 such divisions per evaluation on 10x7, none on
3x3. Cost: under a second per Gragg triple on 3x3, about 20 s (4-6-8) and 35 s
(8-12-16) on 10x7. Its starts: `basedata.har` (as GEMSIM) or our solved
`check` data (as ours).

### (b) Ours in the TABLO: the emulator against GEMSIM and against ours

Percent variables, worst percentage-point gap (emulator: 8-12-16; ours:
Richardson over the K paths named):

| run | emulator 4-6-8 vs 8-12-16 | GEMSIM - emulator (HAR), cell | ours K=2/4 - emulator (check), cell | ours K=8/16 - emulator (check) | emulator: check - HAR start |
|---|---|---|---|---|---|
| 3x3/numeraire_std | 1.7e-12 | 9.8e-07 qxs(Mnfcs,USA,EU_28) | -1.4e-11 qxs(Mnfcs,USA,USA) | -1.7e-11 | 1.6e-07 |
| 3x3/numeraire_unemp | 3.0e-12 | 7.2e-07 qxs(Mnfcs,USA,EU_28) | -7.3e-12 qxs(Food,USA,USA) | -1.7e-11 | 1.6e-07 |
| 3x3/tariff_std | 1.2e-09 | -1.17e-05 qxs(Food,EU_28,ROW) | -4.0e-06 qiw(Food,ROW) | -1.6e-08 | -2.1e-06 |
| 3x3/tariff_unemp | 1.2e-09 | -9.9e-06 valuewu(Food) | -4.0e-06 qiw(Food,ROW) | -1.6e-08 | -2.1e-06 |
| 3x3/prod_std | 1.1e-12 | -1.6e-06 qxs(Food,EU_28,USA) | 2.3e-09 qxwreg(USA) | -1.9e-11 | -3.6e-07 |
| 3x3/prod_unemp | 6.5e-13 | 1.4e-06 qxs(Svces,ROW,USA) | 2.3e-09 qxwreg(USA) | -1.2e-11 | -3.6e-07 |
| 3x3/endow_std | 3.5e-12 | 1.7e-06 qfm(Mnfcs,cgds,EU_28) | -2.0e-10 qiw(Mnfcs,EU_28) | -1.2e-11 | -4.3e-07 |
| 3x3/endow_unemp | 2.8e-12 | -6.5e-06 qxs(Mnfcs,EU_28,USA) | -9.4e-11 qiw(Mnfcs,EU_28) | -9.5e-12 | -5.1e-07 |
| 3x3/exptax_std | 6.7e-14 | 2.6e-06 qxs(Mnfcs,USA,EU_28) | -5.7e-09 qxw(Mnfcs,USA) | -2.2e-11 | 4.9e-07 |
| 3x3/exptax_unemp | 9.8e-14 | -2.6e-07 qxs(Mnfcs,ROW,EU_28) | -5.8e-09 qxw(Mnfcs,USA) | -2.3e-11 | 5.0e-07 |
| 10x7/tariff_unemp | 9.1e-11 | -1.86e-05 qxs(FoodProc,EU_28,JPN) | -7.5e-06 qiw(FoodProc,JPN) | -2.9e-08 | -1.9e-06 |
| 10x7/numeraire_std | 2.7e-11 | 1.7e-06 qxs(Energy,IND,JPN) | 1.7e-10 qgm(Rice,USA) | 1.7e-10 | 1.5e-07 |

At the cell where ours - GEMSIM is worst in each run, ours - emulator (check)
is 1e-13 to 2e-9 points (3x3 tariff_unemp valuewu(Food): GEMSIM - emulator
-9.91e-6, ours - emulator -2.0e-9; 10x7 tariff_unemp
qtmfsd(Svces,FoodProc,EU_28,JPN): -1.86e-5 and 8.5e-14).

Value variables (million USD), the cell where ours - GEMSIM is worst:

| run | cell | ours - GEMSIM | GEMSIM - emulator (HAR) | emulator: check - HAR start | ours K=2/4 - emulator (check) |
|---|---|---|---|---|---|
| 3x3/tariff_std | EV_ALT(ROW) | -3.69e-02 | 2.83e-02 | -4.07e-03 | -4.6e-03 |
| 3x3/tariff_unemp | DTBALi(Food,ROW) | -2.56e-02 | 1.63e-02 | -9.28e-03 | 2.5e-06 |
| 3x3/tariff_unemp | WEV_ALT() | -2.82e-02 | 1.99e-02 | -4.15e-03 | -4.2e-03 |
| 3x3/prod_unemp | WEV() | 7.58e-02 | -6.62e-02 | 9.58e-03 | 3.1e-06 |
| 3x3/endow_std | CNTalleffr(EU_28) | -7.03e-02 | 4.11e-02 | -2.92e-02 | 5.1e-06 |
| 3x3/endow_unemp | DTBAL(EU_28) | 1.96e-01 | -1.97e-01 | -1.74e-03 | 4.4e-08 |
| 3x3/endow_unemp | EV_ALT(EU_28) | -7.25e-02 | 1.03e-02 | -6.21e-02 | 1.1e-05 |
| 3x3/exptax_std | CNTqimisr(Mnfcs,USA,EU_28) | -9.30e-03 | -4.70e-05 | -9.34e-03 | -5.5e-07 |
| 3x3/numeraire_std | EV_ALT(EU_28) | 1.52e-02 | 1.72e-03 | 1.70e-02 | 1.7e-09 |
| 10x7/tariff_unemp | EV_ALT(JPN) | -3.71e-03 | 2.72e-03 | -5.70e-05 | -9.4e-04 |
| 10x7/numeraire_std | EV_ALT(EU_28) | 1.77e-02 | -1.33e-03 | 1.63e-02 | -3.2e-09 |

The `(linear,change)` gaps of ours against the emulator at K = 2/4 (4.6e-3 on
EV_ALT(ROW), 9.4e-4 on 10x7) are the trapezoid quadrature of the path: at
K = 8/16 they are 1.8e-5 and 3.7e-6.

### (a) The reference in our rows

Our K = 8 path is solved; every free cell of `step_8` is then set to
`check (1 + x/100)` from `sl4dump.har`, and, as a control, to the emulator's
exact point from our `check` data. Not injected: the dead cells (zero base
data: 95 on 3x3, 676 on 10x7), kept at ours. Derived (no GEMSIM variable),
3x3 / 10x7 counts, with the rows they use up:

- `QFT(out)`, `PFT(out)` 24 / 154: `QO/AO`, `PS AO/PROFITSLACK` (rows
  `e_qo_link`, `e_zeroprofits`);
- `PET(tot)`, `QET(tot)` 12 / 28: `PM`, `QO/ENDWSLACK` (rows `e_pm_endws` and
  the sluggish cells of `e_qo_endw`);
- `SAVE` 3 / 7: `check psave qsave` (row `e_qsave`); `QGT(gov)` 3 / 7:
  `check yg/pgov` (row `e_govexp`);
- `TPC ... TINC` 24 / 56: `Y (T_check/Y_check + del_taxr*)` from GEMSIM's
  `(change)` ratios (their rows stay tested);
- the CDE cells `CDET`, `CONSHR`, `CDES`, `CDEMM` 24 / 154: solved from their
  own four row families, everything else fixed.

Residual per row: `(lhs - rhs) / max(size(lhs), size(rhs))` (the solve's own
row scale). The three Divisia rows read our `step_7` carry: their relative
scale is the step's increment, so they are given as absolute log residuals.

| run | worst structural row, GEMSIM's point | the emulator's exact point | Divisia rows (abs, log), GEMSIM / emulator | worst gap of the run (measurement table) | same cell? |
|---|---|---|---|---|---|
| 3x3/tariff_unemp | 5.5e-09 e_pms(Food,EU_28,ROW) | 3.5e-10 (a dead-cell pfe row), next 4.9e-14 | pfactwld 6.3e-10 / 6.9e-10; ppriv 9.1e-11 / 1.1e-10; psave 2.0e-10 / 7.8e-11 | 9.85e-06 valuewu(Food) | no: the row is the shocked flow's import price, the gap a value index over Food |
| 3x3/endow_unemp | 9.7e-08 e_mQXSIMPO qxs(Mnfcs,EU_28,USA) | 4.4e-10 (dead-cell pfe row), next 4.9e-14 | ppriv 8.5e-09 / 1.2e-10; psave 1.0e-08 / 1.6e-09; pfactwld 1.4e-09 / 7.6e-10 | 6.66e-06 qxs(Mnfcs,EU_28,USA) | yes |
| 3x3/numeraire_std | 6.2e-09 e_mQXSIMPO qxs(Mnfcs,EU_28,USA) | 5.7e-14 | 9.4e-10, 9.4e-10, 5.2e-10 / below 5e-16 | -9.66e-07 qxs(Mnfcs,USA,EU_28) | no: the same good and pair, the other direction |
| 10x7/tariff_unemp | 7.0e-08 e_mQXSIMPO qxs(FoodProc,EU_28,JPN) | 8.4e-13 | ppriv 6.8e-12 / 2.2e-11; psave 7.1e-11 / 5.5e-13; pfactwld 8.1e-13 / 2.1e-13 | 1.67e-05 qtmfsd(Svces,FoodProc,EU_28,JPN) | the same route (qtmfsd = qxs - atmfsd) |

No levels row is wrong: the TABLO's exact solution satisfies every structural
row to 5e-14 (8.4e-13 on 10x7), GEMSIM's point to 1e-7 at worst, on the flow
of its worst gap. The Divisia rows hold the emulator's point as well as
GEMSIM's except in endow_unemp, where GEMSIM's last `ppriv` and `psave`
increments are off by 8.5e-9 and 1.0e-8 (the emulator's 1.2e-10 and 1.6e-9).

### (c) A second start

Every free cell of the start multiplied by a factor drawn from [0.9, 1.1]
(seed 20261202) before each solve of the K = 4 path, then compared cell by
cell with the default path:

| run | jittered | max relative distance |
|---|---|---|
| 3x3/tariff_unemp | every period, 5090 cells | 1.1e-11 (a carry weight, WS0(ROW)) |
| 3x3/endow_unemp | every period | 9.1e-12 |
| 3x3/numeraire_std | every period | 1.5e-13 |
| 10x7/tariff_unemp | last step, [0.95, 1.05], 12018 cells | 3.0e-14 ([0.99, 1.01]: 3.4e-14) |

From [0.75, 1.25] on 3x3 IPOPT stops at `check` (internal error); from
[0.9, 1.1] on 10x7 (whole path, or the last step alone) it stops at 3000
iterations. Neither found another point.

### The 10x7 numeraire run: GEMSIM's 1e-2 linear changes

GEMSIM reports EV_ALT(EU_28) = -0.0177 and WEV, CNT* of the same size where
ours are 0. The emulator from the HAR gives -0.0164 and from our `check` data
1.4e-10 (ours -3e-9): the change comes from the start data, not from either
solver. The rows say why: with every price up by s = 1 % and no quantity
moving, EV_DECOMPOSITION integrates to `ln(1.01) B_r` with `B_r = sum VXWD(.,r,.)
+ sum VST(.,r) + NETINV(r) - sum VXWD(.,.,r) - sum VTMD(.,r) - SAVE(r)`, the
saving-investment-trade balance identity, 0 in exact data. In the float32
`basedata.har`: B = (0.123, -1.682, 0.018, -0.017, 0.028, -0.012, 0.476)
million USD for (USA, EU_28, CHN, JPN, IND, SSA, ROW), 1.1e-7 of EU_28's
income (float32's resolution): `ln(1.01) B(EU_28)` = -0.0167 against GEMSIM's
-0.0177. On 3x3, B(EU_28) = -1.69: -0.0169 against GEMSIM's -0.0152 and the
emulator's -0.0170. Our `check` solve absorbs the float32 noise, so B = 0 at
our start.

### Who owns each gap

- **Percent variables** (the measurement's 1e-6 to 1.9e-5 points): GEMSIM's.
  GEMSIM - exact TABLO is up to 1.86e-5 points in the very cells where ours
  is worst; ours - exact TABLO from the same start is 1e-13 to 2e-9 there; the
  start point moves them by at most 2.1e-6.
- **Divisia report indices at K = 2/4** (qiw, qxw, qxwreg): ours, the path
  quadrature: up to 7.5e-6 points against the exact TABLO, below GEMSIM's gap
  in the same run, and 3e-8 at K = 8/16.
- **`(change)` and `(linear,change)` values**: GEMSIM's accuracy (up to 0.2
  million USD on DTBAL(EU_28), 3.4e-6 of it) plus the start point (float32
  HAR against our `check`, up to 0.062); ours: 1e-5 on `(change)`, and the
  trapezoid on `(linear,change)` at K = 2/4 (up to 4.6e-3, 1.8e-5 at K = 8/16).
- **The numeraire runs' linear changes**: the float32 HAR (the identity above
  is off by 1e-7 of income), not GEMSIM's method and not ours.
- Not decomposed here: the `del_taxr*` relative gaps of the measurement table
  (ratios near 0, up to 4.2e-3 relative on del_taxrexp(ROW) in 10x7).
