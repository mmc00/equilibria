# GTAPCOUR against GEMSIM: measurement and tolerance (Task 5)

The tolerance the maintainer set from this measurement (2026-12-05) and its
one exception are in "Tolerance" at the end; the same text is next to the
numbers in `src/equilibria/templates/gtapcour/parity.py`.

Measured at **a85635aa** (clean tree), 2026-12-05, on the maintainer's Mac,
one run at a time. Dataset gtapcour_28x3, the 17 runs. Solver: the recipe's
default `newton_relative`. Each run is walked in K and 2K steps, the shock in
equal amounts of its level per step (as GEMSIM), and combined by Richardson
(`parity.richardson_run`): K = 4, and K = 8 for the five FTA runs
(`parity.STEPS`). Reference: GEMSIM 20-40-60 (`gemsim_<run>`), and for the
five FTA runs RunGTAP's gtapcour.exe at 40-80-120 (`gempack_<run>_gragg40`,
`cmf.reference_run`): at 20-40-60 GEMPACK's own step error on
qxs(sgp,EU,MOR) (+3714 %) is 5.4e-3 points.

Columns: worst percentage-point gap and worst relative level gap
((1 + o/100)/(1 + r/100) - 1) over the percent variables, then over the
Divisia reports; worst relative gap of a (change) variable against its
level; worst absolute gap of a (linear,change) variable (million USD); worst
relative gap of an updated.har value (with CVR and SCAL); minutes for the
whole run (both paths) and maximum resident set size (GiB), from
`/usr/bin/time -l`.

| run | K/2K | pct pts (cell) | pct rel | div pts (cell) | div rel | chg rel (cell) | lin abs (cell) | updated.har | min | max RSS |
|---|---|---|---|---|---|---|---|---|---|---|
| endow_enfenr | 4/8 | +1.93e-05 p_VIMS_L(mvt,MOR,ROW) | +1.79e-07 | +6.94e-06 compvalad(mvt,MOR) | +6.61e-08 | +1.85e-03 del_taxrinc(MOR) | -2.41e-04 CNTendwir(Capital,MOR) | -4.14e-06 | 0.87 | 1.57 |
| endow_nefenr | 4/8 | +5.30e-06 pfe(NatRes,for,MOR) | +5.03e-08 | +2.97e-06 qiw(for,MOR) | +3.09e-08 | +9.13e-04 del_taxrinc(MOR) | +2.38e-04 EV_ALT(MOR) | -3.69e-06 | 0.88 | 1.57 |
| exptax_enfenr | 4/8 | +7.88e-06 p_VXMD_L(wal,MOR,EU) | +7.05e-08 | +4.98e-06 qxw(omn,MOR) | +4.87e-08 | +2.35e-03 del_taxrfu(MOR) | -2.24e-04 EV_ALT(EU) | -3.88e-06 | 0.88 | 1.57 |
| exptax_nefenr | 4/8 | -6.91e-06 qfm(wal,wdp,MOR) | -6.50e-08 | +5.19e-06 qxw(wal,MOR) | +4.77e-08 | -1.55e-03 del_taxrinc(MOR) | -4.64e-04 WEV_ALT() | +4.10e-06 | 0.87 | 1.56 |
| prod_enfenr | 4/8 | -8.89e-06 qfm(wal,for,MOR) | -8.13e-08 | -6.79e-06 qiw(for,MOR) | -6.14e-08 | -1.97e-03 del_taxrinc(MOR) | +9.54e-04 WEV_ALT() | +4.00e-06 | 0.85 | 1.53 |
| prod_nefenr | 4/8 | -7.99e-06 qfm(wal,for,MOR) | -7.49e-08 | -4.57e-06 qiw(wdp,MOR) | -4.29e-08 | +3.39e-03 del_taxrfu(MOR) | +1.18e-03 EV_ALT(MOR) | +4.00e-06 | 0.88 | 1.55 |
| mlenfenr | 4/8 | +1.30e-04 p_VXMD_L(btp,MOR,ROW) | +9.74e-07 | -1.83e-04 qxw(btp,MOR) | -7.51e-07 | +4.96e-03 del_taxrinc(MOR) | -3.31e-02 CNTalleffir(lmn,ROW) | -2.40e-06 | 0.88 | 1.67 |
| mlenfetr | 4/8 | -9.92e-05 qxs(btp,MOR,ROW) | -2.44e-06 | -2.81e-04 qxw(btp,MOR) | -1.16e-06 | +5.23e-03 del_taxrinc(MOR) | +5.20e-02 EV_ALT(ROW) | -2.47e-06 | 0.88 | 1.56 |
| mlenuntr | 4/8 | +1.04e-04 p_VXMD_L(mtp,MOR,ROW) | -2.33e-06 | -2.36e-04 qxw(btp,MOR) | -9.59e-07 | -6.14e-03 del_taxrinc(MOR) | -3.13e-02 CNTalleffir(lmn,ROW) | -2.64e-06 | 0.86 | 1.60 |
| mlnefenr | 4/8 | -1.52e-04 qxs(btp,MOR,ROW) | -2.05e-06 | -4.01e-04 qxw(btp,MOR) | -1.24e-06 | -9.00e-03 del_taxrinc(MOR) | -4.79e-02 EV_ALT(ROW) | -2.79e-06 | 0.87 | 1.57 |
| mlnefetr | 4/8 | -1.95e-04 qxs(btp,MOR,ROW) | +4.32e-07 | -5.08e-04 qxw(btp,MOR) | -1.58e-06 | -3.15e-03 del_taxrfu(MOR) | -3.19e-02 CNTalleffir(lmn,ROW) | -2.66e-06 | 0.93 | 1.60 |
| mlneuntr | 4/8 | -1.85e-04 qxs(btp,MOR,ROW) | +2.08e-06 | -3.26e-04 qxw(btp,MOR) | -1.01e-06 | -2.04e-03 del_taxrfu(MOR) | +2.50e-02 EV_ALT(ROW) | +2.78e-06 | 0.91 | 1.64 |
| ftenfenr | 8/16 | -2.96e-04 qxs(sgp,EU,MOR) | -2.53e-06 | +1.17e-03 qiw(sgp,MOR) | +1.20e-05 | -9.63e-02 del_taxrinc(MOR) | -2.22e-03 CNTalleffr(EU) | -4.33e-06 | 1.90 | 2.52 |
| ftenfetr | 8/16 | -2.20e-03 qxs(sgp,EU,MOR) | -2.99e-06 | +1.15e-03 qiw(sgp,MOR) | +1.19e-05 | +2.90e-02 del_taxrinc(MOR) | -2.64e-03 WEV_ALT() | -3.22e-06 | 1.93 | 2.38 |
| ftnefenr | 8/16 | -1.11e-03 qxs(sgp,EU,MOR) | -1.59e-06 | +1.21e-03 qiw(sgp,MOR) | +1.19e-05 | +4.17e-02 del_taxrinc(MOR) | -4.03e-03 WEV_ALT() | -2.65e-06 | 1.90 | 2.46 |
| ftnefetr | 8/16 | -1.64e-03 p_VXMD_L(sgp,EU,MOR) | -1.47e-06 | +1.18e-03 qiw(sgp,MOR) | +1.19e-05 | +5.02e-02 del_taxrgc(MOR) | -4.53e-03 WEV_ALT() | -3.33e-06 | 1.98 | 2.10 |
| ftneuntr | 8/16 | +9.83e-04 p_VXMD_L(sgp,EU,MOR) | -1.88e-06 | +1.16e-03 qiw(sgp,MOR) | +1.20e-05 | -2.47e-02 del_taxrgc(MOR) | -2.43e-03 WEV_ALT() | -4.43e-06 | 1.92 | 2.43 |

Every run is 0.85 to 0.93 minutes at K = 4 and 1.90 to 1.98 at K = 8, under
the 3-minute Pyomo cap (ADR-0014), and at most 2.52 GiB.

## GEMPACK against itself (the ml runs)

The ml gaps sit on cells that move by 140 to 550 %. To tell whose they are,
the six ml runs were solved again on the Windows VM with RunGTAP's
gtapcour.exe at Gragg 40-80-120 (scratch copies of the Command files with
the steps line changed; about 21 seconds a job; not recorded, maintainer
2026-12-05). Against GEMSIM 20-40-60:

- RunGTAP's exe at 20-40-60 (`gempack_<run>`): up to 1.7e-4 points
  (qxw(btp,MOR), mlnefetr), both signs.
- RunGTAP's exe at 40-80-120: up to 2.3e-4 points (qxw(btp,MOR) and
  p_VXMD_L(btp,MOR,ROW), mlnefetr), both signs.

That is about 1e-6 of the level: sl4dump.har holds float32 numbers (7
figures; at 256 to 512 % one unit in the last place is 3.05e-5 points).

Ours on mlnefetr, walked at Richardson 4/8 and 8/16:

| cell | kind | 4/8 vs GEMSIM 20-40-60 | 8/16 vs GEMSIM 20-40-60 | 8/16 vs exe 40-80-120 |
|---|---|---|---|---|
| qxw(btp,MOR) | Divisia | -5.08e-04 | -1.52e-04 | +7.68e-05 |
| qxs(btp,MOR,ROW) | percent | -1.95e-04 | -1.95e-04 | -1.95e-04 |
| p_VXMD_L(btp,MOR,ROW) | percent | -1.06e-04 | -1.06e-04 | +1.08e-04 |
| p_VIMS_L(btp,MOR,ROW) | percent | -1.22e-04 | -1.22e-04 | -1.22e-04 |
| p_ZETA(mtp,MOR) | percent | -3.47e-06 | -3.47e-06 | +1.94e-05 |

The percent cells do not move with K and sit inside GEMPACK's spread: they
are the reference's float32 figures, not ours. qxw(btp,MOR), a sum along the
shock path, is our step error: it falls 3.4x from 4/8 to 8/16 and then sits
inside the spread. It is negative in all six ml runs (1.8e-4 to 5.1e-4
points, 1.6e-6 of the level at most), inside the tolerance below.

## qiw(sgp,MOR) in the FTA runs

The same step error, larger: qiw(sgp,MOR) is 1.15e-3 to 1.21e-3 points off
(1.2e-5 of the level) at Richardson 8/16 in the five FTA runs, and 7e-5 at
16/32 (previous session's measurement on ftenfenr). 16/32 takes about 4.5
minutes a run on Pyomo, past the 3-minute cap.

## Tolerance (maintainer, 2026-12-05)

- **Percent and Divisia cells are judged as levels**, by the rule of the
  values: within 1e-5 of the level (1 + x/100) (`TOL_REL`), or within 1e-4
  points (`TOL_POINTS`) where the level falls near zero (below -90 %).
  gtap6 judges points only (1e-4); GTAPCOUR moves cells by up to +3714 %,
  where 1e-4 points is below the reference's float32 figures. Near 0 % the
  level rule allows 1e-3 points, 10x gtap6's; the maintainer chose one rule
  for levels and values. Measured worst: 3e-6 of the level for percent
  cells, 1.6e-6 for Divisia ones in the 12 runs at K = 4.
- **updated.har values** (with CVR and SCAL) within 1e-5 relative
  (`TOL_VALUES`), as gtap6. Measured worst 4.4e-6.
- **(change) and (linear,change) variables** (EV, the CNT decomposition,
  `del_*`, DTBAL) are compared and reported, with no bound, as gtap6.
- **One exception** (`parity.CELL_EXCEPTIONS`): qiw(sgp,MOR) in the five FTA
  runs, held to 1.5e-3 points against the 40-80-120 reference. The JAX port
  walks these runs in 16/32 steps and drops the exception (maintainer,
  2026-12-05).

The worst Divisia level gap of the FTA runs outside qiw(sgp,MOR) is not in
this table; the parity tests judge every cell. All 17 runs of
`tests/templates/gtapcour/test_gtapcour_parity.py` pass at **0191b194**
(clean tree, 2026-12-05, the `eq-mumps` env with MUMPS): 20.5 minutes for
the 17, at most 2.25 GiB resident; 0.85 to 1.0 minutes a run at K = 4, 1.9
to 2.05 at K = 8.
