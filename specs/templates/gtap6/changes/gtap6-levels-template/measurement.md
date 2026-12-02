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
