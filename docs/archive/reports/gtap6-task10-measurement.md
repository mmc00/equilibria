# GTAP 6.2 against GEMSIM: measurement (Task 10, no tolerance)

Measured at **11388ce2** (clean tree), 2026-12-02 19:29–21:51, on the maintainer's Mac, one run
at a time, each under a watchdog (11 GB resident over the process tree,
sampled every 5 s, or 30 minutes). Datasets gtap6_3x3, gtap6_10x7 and
gtap6_20x41, 5 shocks x 2 closures each. Solver: the recipe's default
``newton_relative`` (``newton_tr`` with MUMPS, every row scaled by its size;
the ``eq-mumps`` conda env with ``PYTHONPATH=src``).

Default (in parity): the shock walked in K = 2 and K = 4 step periods,
Richardson over the two (``parity.richardson_run``: the K path is freed
before the 2K path is built). Every one of the 234 sl4dump.har variables is
compared (2176 cells on 3x3, 22536 on 10x7,
728483 on 20x41); cells whose base data is 0 are excluded and counted
(95 on 3x3, 676 on 10x7, 13385 on 20x41).

Columns: worst percentage-point gap and worst relative level gap over the
percent variables (levels and Divisia reports); worst relative gap of a
(change) variable against its level; worst absolute gap (million USD) and
worst relative gap (to the variable's largest reference cell) of a
(linear,change) variable; worst relative gap of an updated.har value.
Fisher: the end-point variant (one solve, the three in-solve Divisia rows as
Fisher indices; Decision 1), its worst point gap over the levels variables, and
over the Divisia reports, which it can only take in one trapezoid step. Time
(minutes) and memory are for the whole run (K = 2, K = 4 and Fisher) from
``/usr/bin/time -l``: maximum resident set size and peak memory footprint (GiB).

| run | pct+div pts | rel | chg rel (cell) | lin abs (cell) | lin rel | updated.har | Fisher lvl pts | Fisher 1-step div pts | min | max RSS | footprint |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3x3/numeraire_std | -9.66e-07 qtmfsd(Svces,Mnfcs,USA,EU_28) | -9.7e-09 | -5.0e-08 DTBALi(Svces,ROW) | 1.5e-02 EV_ALT(EU_28) | -1.0e+00 | 1.0e-06 | -9.7e-07 qtmfsd(Svces,Mnfcs,USA,EU_28) | 5.0e-07 | 0.07 | 0.24 | 0.18 |
| 3x3/numeraire_unemp | -7.04e-07 qtmfsd(Svces,Mnfcs,USA,EU_28) | -7.0e-09 | -8.4e-08 DTBALi(Svces,ROW) | 1.7e-02 EV_ALT(EU_28) | 1.0e+00 | 9.9e-07 | -7.0e-07 qxs(Mnfcs,USA,EU_28) | 6.5e-07 | 0.08 | 0.24 | 0.18 |
| 3x3/tariff_std | 9.60e-06 qtmfsd(Svces,Food,EU_28,ROW) | 7.6e-08 | 5.6e-07 DTBALi(Food,EU_28) | -3.7e-02 EV_ALT(ROW) | -2.4e-05 | 1.0e-06 | 9.6e-06 qtmfsd(Svces,Food,EU_28,ROW) | 8.6e-02 | 0.08 | 0.24 | 0.18 |
| 3x3/tariff_unemp | 9.85e-06 valuewu(Food) | 9.9e-08 | -1.8e-06 del_taxrexp(EU_28) | -2.8e-02 WEV_ALT() | -2.2e-05 | 1.1e-06 | 9.8e-06 valuewu(Food) | 8.6e-02 | 0.08 | 0.24 | 0.18 |
| 3x3/prod_std | 1.59e-06 qtmfsd(Svces,Food,EU_28,USA) | 1.7e-08 | 3.1e-07 DTBALi(Mnfcs,EU_28) | -2.1e-02 WEV_ALT() | -8.7e-06 | 1.1e-06 | -2.3e-05 ppriv(USA) | -4.2e-04 | 0.07 | 0.24 | 0.18 |
| 3x3/prod_unemp | -1.47e-06 qxs(Svces,ROW,USA) | -1.4e-08 | 1.3e-07 DTBALi(Svces,USA) | 2.9e-02 WEV_ALT() | 8.5e-06 | 1.2e-06 | 2.3e-05 pfactreal(SkLab,USA) | -4.2e-04 | 0.07 | 0.24 | 0.18 |
| 3x3/endow_std | -1.68e-06 qtmfsd(Svces,Mnfcs,USA,EU_28) | -1.7e-08 | 9.3e-07 DTBALi(Mnfcs,EU_28) | -7.0e-02 CNTalleffr(EU_28) | 2.3e-05 | 1.3e-06 | 7.7e-05 psave(USA) | -9.8e-05 | 0.07 | 0.24 | 0.18 |
| 3x3/endow_unemp | 6.67e-06 qxs(Mnfcs,EU_28,USA) | 6.4e-08 | 1.1e-05 DTBALi(Mnfcs,EU_28) | -7.3e-02 EV_ALT(EU_28) | -2.3e-05 | 1.1e-06 | 5.8e-05 psave(USA) | 8.0e-05 | 0.07 | 0.24 | 0.18 |
| 3x3/exptax_std | -2.10e-06 qtmfsd(Svces,Mnfcs,USA,EU_28) | -1.8e-08 | 9.5e-08 DTBALi(Food,USA) | -9.3e-03 CNTqimisr(Mnfcs,USA,EU_28) | -1.5e-05 | 1.0e-06 | -2.1e-06 qxs(Mnfcs,USA,EU_28) | 1.7e-03 | 0.07 | 0.24 | 0.18 |
| 3x3/exptax_unemp | 3.97e-07 qtmfsd(Svces,Mnfcs,ROW,EU_28) | 4.0e-09 | -1.0e-07 del_taxrexp(EU_28) | -7.9e-03 CNTqimisr(Mnfcs,USA,EU_28) | -1.3e-05 | 1.0e-06 | 4.0e-07 qtmfsd(Svces,Mnfcs,ROW,EU_28) | 1.7e-03 | 0.07 | 0.24 | 0.18 |
| 10x7/numeraire_std | -1.73e-06 qtmfsd(Svces,Energy,IND,JPN) | -1.7e-08 | -3.3e-07 DTBAL(JPN) | 1.8e-02 EV_ALT(EU_28) | -1.0e+00 | -3.5e-06 | -1.7e-06 qxs(Energy,IND,JPN) | -8.9e-07 | 0.35 | 0.73 | 0.52 |
| 10x7/numeraire_unemp | 1.68e-06 qxs(Energy,CHN,ROW) | 1.7e-08 | -4.1e-07 DTBAL(JPN) | 2.4e-02 EV_ALT(EU_28) | 1.0e+00 | -3.5e-06 | 1.7e-06 qxs(Energy,CHN,ROW) | 1.3e-06 | 0.36 | 0.74 | 0.50 |
| 10x7/tariff_std | 1.07e-05 qxs(FoodProc,EU_28,JPN) | 6.9e-08 | -2.3e-05 del_taxrexp(JPN) | -3.4e-03 EV_ALT(JPN) | 1.6e-05 | -3.5e-06 | 1.1e-05 qxs(FoodProc,EU_28,JPN) | 1.1e-01 | 0.36 | 0.74 | 0.53 |
| 10x7/tariff_unemp | 1.67e-05 qxs(FoodProc,EU_28,JPN) | 1.1e-07 | 4.2e-03 del_taxrexp(JPN) | -3.7e-03 EV_ALT(JPN) | -1.4e-05 | -3.4e-06 | 1.7e-05 qxs(FoodProc,EU_28,JPN) | 1.1e-01 | 0.36 | 0.73 | 0.51 |
| 10x7/prod_std | 2.87e-06 pfactreal(Land,USA) | 3.0e-08 | -1.3e-05 del_taxrexp(JPN) | -2.9e-02 CNTalleffr(ROW) | -2.1e-05 | -3.2e-06 | 1.1e-05 pfactreal(Land,USA) | -7.8e-04 | 0.35 | 0.73 | 0.54 |
| 10x7/prod_unemp | -1.59e-06 qxs(Textiles,USA,IND) | -1.8e-08 | 1.7e-05 del_taxrexp(JPN) | -3.5e-02 WEV_ALT() | -1.5e-05 | -3.5e-06 | -8.6e-06 ppriv(USA) | -7.8e-04 | 0.35 | 0.73 | 0.51 |
| 10x7/endow_std | 1.94e-06 qxs(Energy,EU_28,JPN) | 1.8e-08 | -4.3e-05 del_taxrexp(JPN) | -1.4e-01 WEV_ALT() | -4.9e-05 | -3.4e-06 | 7.7e-05 psave(CHN) | 2.8e-04 | 0.35 | 0.74 | 0.51 |
| 10x7/endow_unemp | 1.79e-06 qfm(FoodProc,cgds,EU_28) | 1.8e-08 | -8.3e-05 del_taxrexp(JPN) | -5.5e-02 EV_ALT(EU_28) | -6.1e-05 | -3.5e-06 | 5.8e-05 psave(JPN) | 2.0e-04 | 0.35 | 0.75 | 0.52 |
| 10x7/exptax_std | -6.06e-07 qxs(Manuf,USA,EU_28) | -5.3e-09 | -1.4e-07 del_taxrexp(JPN) | -4.5e-03 CNTqimisr(Manuf,USA,EU_28) | -1.2e-05 | -3.2e-06 | -6.1e-07 qxs(Manuf,USA,EU_28) | 1.4e-03 | 0.35 | 0.75 | 0.51 |
| 10x7/exptax_unemp | 5.40e-07 qxs(Manuf,USA,EU_28) | 4.8e-09 | 3.0e-07 del_taxrout(IND) | -8.1e-03 CNTqimisr(Manuf,USA,EU_28) | -2.2e-05 | -3.5e-06 | 5.3e-07 qxs(Manuf,USA,EU_28) | 1.4e-03 | 0.35 | 0.73 | 0.51 |
| 20x41/numeraire_std | -4.36e-06 qtmfsd(Services,Compu,COL,MEX) | -4.4e-08 | 1.4e+00 del_taxrgc(CHL) | 1.5e-02 EV_ALT(EU_28) | 1.0e+00 | -9.4e-05 | -4.4e-06 qxs(Compu,COL,MEX) | -3.3e-06 | 13.54 | 8.58 | 13.57 |
| 20x41/numeraire_unemp | -4.43e-06 qxs(Compu,COL,MEX) | -4.4e-08 | 2.1e+00 del_taxrgc(KOR) | 1.5e-02 EV_ALT(EU_28) | -1.0e+00 | -9.4e-05 | -4.4e-06 qxs(Compu,COL,MEX) | -3.4e-06 | 13.45 | 9.10 | 13.57 |
| 20x41/tariff_std | 2.99e-03 qxw(MeatProd,CHN) | 3.0e-05 | 4.1e+00 del_taxrgc(MEX) | -3.9e-01 EV_ALT(CHN) | -1.2e-03 | -9.4e-05 | 2.7e-03 vxwfob(MeatProd,CHN) | 4.5e-01 | 13.60 | 8.81 | 13.56 |
| 20x41/tariff_unemp | 3.00e-03 qxw(MeatProd,CHN) | 3.0e-05 | -1.7e+00 del_taxrgc(AUS) | -4.0e-01 EV_ALT(CHN) | -9.8e-04 | -9.4e-05 | 2.7e-03 vxwfob(MeatProd,CHN) | 4.5e-01 | 13.63 | 9.62 | 13.57 |
| 20x41/prod_std | 6.27e-06 qiw(ElMaEq,MEX) | 6.2e-08 | 2.5e+00 del_taxrgc(KOR) | -5.3e-03 WEV_ALT() | -4.7e-05 | -9.4e-05 | 5.6e-06 viwcif(ElMaEq,MEX) | 1.9e-03 | 13.55 | 9.24 | 13.56 |
| 20x41/prod_unemp | 7.30e-06 qiw(ElMaEq,MEX) | 7.3e-08 | 1.4e+00 del_taxrgc(ARG) | -4.6e-03 CNTalleffir(ElMaEq,MEX) | -2.2e-05 | -9.4e-05 | 6.6e-06 viwcif(ElMaEq,MEX) | 1.9e-03 | 13.47 | 8.99 | 13.57 |
| 20x41/endow_std | 6.20e-06 qxs(Compu,EU_28,CAN) | 5.9e-08 | 1.6e+00 del_taxrgc(KOR) | -6.0e-02 WEV_ALT() | -5.7e-05 | -9.4e-05 | 7.3e-05 psave(BRA) | 9.9e-05 | 13.60 | 8.71 | 13.59 |
| 20x41/endow_unemp | 5.69e-06 qtmfsd(Services,Compu,EU_28,COL) | -5.4e-08 | 1.9e+00 del_taxrgc(AUS) | -8.1e-02 CNTalleffr(EU_28) | -7.1e-05 | -9.4e-05 | 5.6e-05 psave(BRA) | 1.1e-04 | 14.16 | 7.98 | 13.57 |
| 20x41/exptax_std | -1.16e-06 qtmfsd(Services,Chem,USA,EU_28) | -1.0e-08 | 1.6e+00 del_taxrgc(AUS) | 2.8e-03 WEV_ALT() | 1.9e-05 | -9.4e-05 | -1.2e-06 qtmfsd(Services,Chem,USA,EU_28) | 8.6e-04 | 13.97 | 8.02 | 13.57 |
| 20x41/exptax_unemp | 4.42e-07 qtmfsd(Services,Chem,ZAF,EU_28) | 4.5e-09 | 3.2e+00 del_taxrgc(ARG) | 2.9e-03 CNTalleffr(EU_28) | 2.6e-05 | -9.4e-05 | 4.4e-07 qxs(Chem,ZAF,EU_28) | 8.6e-04 | 13.87 | 8.24 | 13.56 |

gtap6_20x41 (384 195 free cells per period): build time before the first
solve, and Newton steps per period (check, then the steps), per path:

| run | K = 2 | K = 4 | Fisher |
|---|---|---|---|
| numeraire_std | 1.8 min; 1,6,6 | 2.6 min; 1,5,5,5,5 | 1.3 min; 1,7 |
| numeraire_unemp | 1.7 min; 1,6,6 | 2.6 min; 1,5,5,5,5 | 1.3 min; 1,7 |
| tariff_std | 1.7 min; 1,14,14 | 2.6 min; 1,6,6,6,6 | 1.3 min; 1,21 |
| tariff_unemp | 1.7 min; 1,14,14 | 2.6 min; 1,6,6,6,6 | 1.3 min; 1,21 |
| prod_std | 1.7 min; 1,13,13 | 2.6 min; 1,5,5,5,5 | 1.3 min; 1,17 |
| prod_unemp | 1.7 min; 1,13,13 | 2.6 min; 1,5,5,5,5 | 1.3 min; 1,17 |
| endow_std | 1.7 min; 1,7,7 | 2.7 min; 1,5,5,5,5 | 1.3 min; 1,7 |
| endow_unemp | 1.8 min; 1,7,7 | 2.7 min; 1,5,5,5,5 | 1.3 min; 1,7 |
| exptax_std | 1.8 min; 1,5,5 | 2.7 min; 1,4,4,4,4 | 1.3 min; 1,5 |
| exptax_unemp | 1.8 min; 1,5,5 | 2.7 min; 1,4,4,4,4 | 1.3 min; 1,5 |

Notes, measurements only

(placeholder)


## Cross-injection

(To be filled)

Notes, measurements only

(placeholder)


## Cross-injection

(To be filled)

Notes, measurements only

(placeholder)

## gtap6_20x41: size, not solved

(placeholder)
