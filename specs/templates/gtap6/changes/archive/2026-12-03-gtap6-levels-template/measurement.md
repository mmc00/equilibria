# GTAP 6.2 against GEMSIM: measurement and tolerance (Tasks 10 to 12)

The tolerance the maintainer set from this measurement (2026-12-03) and its two
exceptions are at the end of this section, in "Tolerance"; the evidence behind
the exceptions is in "Cross-injection", "gtap6_20x41". The same text is in
design.md, Decision 3, and next to the numbers in
`src/equilibria/templates/gtap6/parity.py`.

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


To regenerate the table (each run in its own process under `/usr/bin/time -l`
and the watchdog above; gtap6_20x41 needs about 9 GB and 14 minutes per run,
so run it only where that headroom exists, one run at a time):

```bash
PY=/opt/homebrew/envs/eq-mumps/bin/python   # PyMUMPS, for newton_relative
PYTHONPATH=src $PY scripts/gempack/measure_gtap6.py all --dir <dir> \
    --only gtap6_3x3,gtap6_10x7,gtap6_20x41 --max-rss-gb 11 --max-minutes 30
PYTHONPATH=src $PY scripts/gempack/measure_gtap6.py table --dir <dir> \
    --sha "$(git rev-parse --short HEAD)" --date "$(date +%F)"
```

`run <dataset> <experiment> --dir <dir> [--steps 4,8] [--no-fisher]` measures
one run (the K = 4/8 check of the MeatProd cell below used `--steps 4,8
--no-fisher`). The `table` output also lists every run past the tolerance with
the exceptions applied (`RunGaps.over_tolerance`).

Notes, measurements only:

- Every period of every path converged (`newton_relative`, relative residual
  below 1e-10). On 3x3 and 10x7 the worst percent or Divisia gap is 1.67e-5
  points (10x7 tariff_unemp, qxs(FoodProc,EU_28,JPN)); on 20x41 it is 7.3e-6
  outside the tariff runs. The tariff runs' 3.0e-3 on qxw(MeatProd,CHN) is
  Exception 1 below.
- updated.har values: worst 1.3e-6 relative on 3x3, 3.5e-6 on 10x7 (VIWS,
  float32 data), 9.4e-5 on 20x41, always a VIWS cell where the data break
  their own identity (Exception 2 below).
- In the numeraire runs every linear change is 0 in ours and about 1e-2
  million USD in GEMSIM's sl4dump.har (EV_ALT, CNTalleffr, CNTqimr): the
  relative column is then 1.0 by construction. The cause is the float32 HAR
  (cross-injection, "The 10x7 numeraire run").
- `(change)` variables, worst on 3x3 and 10x7: 4.2e-3 relative to the level
  on del_taxrexp(JPN) in 10x7 tariff_unemp (a level near 0: regions with no
  export taxes), 1.1e-5 relative elsewhere (DTBALi); absolute, 0.196 million
  USD on DTBAL(EU_28) (3x3 endow_unemp, 3.4e-6 of it) and 0.11 on EV(EU_28)
  (10x7 endow_std). `(linear,change)`: 0.073 million USD absolute on 3x3
  (EV_ALT(EU_28), endow_unemp) and 0.14 on 10x7 (WEV_ALT, endow_std), 6.1e-5
  relative to the variable's largest cell outside the numeraire runs. On
  20x41: 0.35 million USD on EV(CHN) and 0.40 on EV_ALT(CHN) (tariff_unemp);
  `del_taxrgc` shows relative gaps of 1.4 to 4.1 because its level TGC is
  1e-21 to 1e-26 (no tax on government purchases): the relative measure is
  0/0 there, and its absolute gap is at round-off. No bound is set for these
  two kinds yet.
- Before 9e5b2fc5 the 10x7 numeraire runs missed by 0.88 and 1.08 points on
  qxs(Rice,CHN,CHN): IPOPT's absolute tolerance left that flow (VXMD = 2e-6)
  2.7 % off in one step. Rows are now scaled by their own size in the solve.
- gtap6_20x41 is 527 127 variables and 384 195 rows = free cells per period
  (square), 1 463 219 Jacobian nonzeros. Its runs take 13.4 to 14.2 minutes
  (K = 2, K = 4 and Fisher) with a peak of 8.0 to 9.6 GB resident.
- One K = 4 pass with no Richardson on 10x7 leaves the percent variables and
  the values where they are, but the Divisia reports (qiw, qxw, qxwreg) go to
  6.7e-3 points off in the tariff runs: Richardson over K = 2 and 4 stays the
  parity default.

## Tolerance (maintainer, 2026-12-03)

- **Percent and Divisia variables**: every compared cell within **1e-4
  percentage points** of sl4dump.har (as SIMPLE). Measured worst: 1.67e-5 on
  3x3 and 10x7, 7.3e-6 on 20x41 outside Exception 1.
- **updated.har values**: every cell within **1e-5 relative**, above the
  float32 noise of the data. Measured worst: 3.5e-6 on 10x7, outside
  Exception 2.
- **(change) and (linear,change)** variables: compared and reported (notes
  above), no bound yet.
- **Exception 1**, gtap6_20x41 tariff_std and tariff_unemp,
  `qxw(MeatProd,CHN)` and `vxwfob(MeatProd,CHN)`: GEMSIM's own accuracy (see
  "gtap6_20x41: qxw(MeatProd,CHN)" below). tariff_unemp's two cells are held
  at 1e-4 points to GEMSIM's 20-40-60 rerun (qxw 0.006072, vxwfob 0.000972);
  tariff_std has no finer GEMSIM run recorded, so its two cells are held to
  3.0e-3 points against the recorded run (the measured 2.99e-3 rounded up)
  until one is. `parity.CELL_EXCEPTIONS`. **Superseded**: the two tariff runs
  now compare against GEMSIM's recorded 20-40-60 runs (`cmf.REFERENCE_STEPS`;
  27 tariff_unemp cells past 1e-4 against 2-4-6 are within 3.9e-7 of
  20-40-60, and tariff_std's qxw is 0.003254 in both), so no cell exception
  is left (design, Decision 17).
- **Exception 2**, gtap6_20x41, VIWS: basedata.har breaks VIWS = VXWD +
  sum_m VTWR (61 cells by more than 1e-5, one more at 9.9e-6), so every VIWS
  cell is compared against GEMSIM's updated VXWD + sum_m VTWR instead of its
  updated VIWS; a 1e-5 cut-off missed (FoodProd,EGY,EU_28) by 3e-7 (see
  "gtap6_20x41: VIWS" below). `parity.value_identity_cells`;
  `tests/templates/gtap6/test_gtap6_data.py::test_viws_identity_in_the_data`
  fails if the data are fixed.
- The parity test is `tests/templates/gtap6/test_gtap6_parity.py` (30 runs;
  20x41 `slow`, local only). At its commit 3x3 takes 2.3 s per run and 10x7
  16 s per run.

## Cross-injection (gempack-to-blocks step 8)

Run at **ea0ab115** (clean tree), 2026-12-02, one process at a time, each
under 10 minutes and 2.2 GB. Four runs on the four steps the skill asks for
(the worst run of each dataset, 3x3 and 10x7 tariff_unemp, plus 3x3
endow_unemp and numeraire_std); the emulator also on every 3x3 run and on
10x7 numeraire_std. gtap6_20x41 was not solved then: its two gaps have their
own evidence in "gtap6_20x41" at the end. The emulator is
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

### gtap6_20x41: qxw(MeatProd,CHN) in the tariff runs (Exception 1)

The worst percent cell of both tariff runs, and the only worst cell past
1e-4 points in the 30 runs: 2.99e-3 points in
tariff_std (reference 0.000264) and 3.00e-3 in tariff_unemp (reference
0.003073, ours 0.006072); 3.0e-5 relative in level. qxw(MeatProd,CHN) is an
export index of China's meat whose bilateral components nearly cancel (its
change is a few thousandths of a percent while qxwreg(CHN) moves 0.66 %).

- **Ours is step-stable.** Richardson over K = 2/4 and over K = 4/8 give the
  same gap, 2.9985e-3 points (tariff_unemp, K = 4/8 run at 230f8792,
  `measure_gtap6.py run gtap6_20x41 tariff_unemp --steps 4,8 --no-fisher`).
- **GEMSIM at finer steps moves to ours.** Rerun on Windows (GEMPACK 11.3.004,
  the references of main 6d2e40aa), tariff_unemp: Gragg 8-16-24 gives qxw
  0.006071 and 20-40-60 gives 0.006072, against the recorded 2-4-6's 0.003073;
  ours is 0.006072. vxwfob(MeatProd,CHN): recorded -0.001684, 8-16-24 and
  20-40-60 0.000972 (the Fisher variant's gap on it: 2.7e-3). No finer GEMSIM run of tariff_std is recorded.
- **GEMSIM's point in our rows.** The recorded reference injected into our
  K = 4 path satisfies the MeatProd/CHN rows to 1.3e-5 (row scale as in (a)
  above; worst row anywhere 2.4e-4, e_ppriv_con(SouthAsia)), and a second
  start (every free cell moved) reconverges to the same point.

So the gap is GEMSIM's Gragg 2-4-6 accuracy on a nearly cancelling index, not
ours; vxwfob of the same cell is off GEMSIM's finer run the same way. The
table lists the worst cell of a run only, so whether another cell of the two
tariff runs passes 1e-4 is not measured here: the parity test names every
variable past it.

### gtap6_20x41: VIWS in updated.har (Exception 2)

The worst updated value in every 20x41 run is a VIWS cell: -9.43e-5 relative
at (Fishing,AUS,EU_28), 61 cells past 1e-5. basedata.har itself breaks the
TABLO identity VIWS = VXWD + sum_m VTWR: -9.41e-5 at that cell and 61 cells
past 1e-5 (`(VXWD + sum VTWR - VIWS) / VIWS`); none in 3x3 or 10x7, where the
worst is 3.0e-7 and -3.0e-6. Our levels model enforces the identity, so our
check VIWS equals the data's VXWD + sum VTWR (to 2.0e-6) and not the data's
VIWS. GEMSIM carries VIWS as it is given: its numeraire run scales every VIWS
cell by the same factor (worst deviation 4.5e-7), and its updated VXWD + sum
VTWR still misses its updated VIWS by -9.4e-5 at the same cell. The gap is the
data's, not either model's. Next below the threshold: (FoodProd,EGY,EU_28),
data imbalance -9.9e-6, where our check VIWS is -1.03e-5 off the data's VIWS;
it is compared against GEMSIM's VIWS like every cell under the threshold.
