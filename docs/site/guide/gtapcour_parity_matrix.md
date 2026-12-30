# GTAPCOUR parity matrix

<!-- The table between the markers is generated: do not edit it by hand.
     Regenerate: PYTHONPATH=src:. python scripts/gtapcour/parity_matrix.py -->

Every recorded GEMPACK run of RunGTAP's GTAPCOUR on its three datasets, run through
{py:func}`equilibria.gtapcour.replicate` on JAX and compared with GEMPACK cell by
cell: all 252 variables of `sl4dump.har`, and every value of `updated.har`
within 1e-5 relative. The EV and its decomposition (`EV`, `EV_ALT`, `CNT*`) are
within 1e-6 of the region's income (10 cents per 100,000 dollars). The other
`(change)` variables are compared but have no bound yet. The shocks: `endow`, `exptax` and `prod` (as in
{doc}`gtap6_parity_matrix`), `ft` (the Morocco-EU free-trade area) and `ml`
(multilateral liberalisation); the closures: the six of
{doc}`gtapcour_quickstart`, Step 3.

The datasets: `gtapcour_28x3`, RunGTAP's own (Morocco, EU, ROW; 17 runs of
gtapcour.exe at 20-40-60 and, for the FTA runs, at 40-80-120), and two built
from public RunGTAP data with GTAPCOUR's Cournot headers added (MAR-290; six runs
each, gtapcour.exe at 20-40-60): `gtapcour_3x3` (BOOK3X3: USA, EU, ROW; its
RORDELTA = 0) and `gtapcour_10x10` (TP07: CHN plays Morocco, E_U the EU).

How to read a row: the worst cell is the largest gap between our result and
GEMPACK's over the whole run; *within* means no cell of the run is past its
bound.

<!-- matrix:begin -->
| Dataset | Shock | Closure | Hermite nodes | Worst percent cell (points) | Worst updated value (relative, bound 1e-05) | Status | Minutes |
|---|---|---|---|---|---|---|---|
| `gtapcour_28x3` | endow | enfenr | 8 | 1.3e-05 `qfd(mvt,mvt,MOR)` | 4.1e-06 `VTWR(0, 8, 2, 2)` | within | 0.23 |
| `gtapcour_28x3` | endow | nefenr | 8 | 5.4e-06 `qfd(wal,vof,MOR)` | 3.7e-06 `VIFM(21, 26, 1)` | within | 0.09 |
| `gtapcour_28x3` | exptax | enfenr | 8 | 8.8e-06 `p_VXMD_L(wal,MOR,EU)` | 3.9e-06 `VIFM(21, 26, 1)` | within | 0.08 |
| `gtapcour_28x3` | exptax | nefenr | 8 | 6.8e-06 `qxs(wal,MOR,EU)` | 4.1e-06 `VIFM(8, 26, 2)` | within | 0.09 |
| `gtapcour_28x3` | ft | enfenr | 8 | 3.0e-04 `qxs(sgp,EU,MOR)` | 4.3e-06 `VDFA(18, 23, 0)` | within | 0.10 |
| `gtapcour_28x3` | ft | enfetr | 8 | 2.2e-03 `qtmfsd(srv,sgp,EU,MOR)` | 3.2e-06 `VDFA(18, 23, 0)` | within | 0.10 |
| `gtapcour_28x3` | ft | nefenr | 8 | 1.1e-03 `qtmfsd(srv,sgp,EU,MOR)` | 2.7e-06 `VST(0, 1)` | within | 0.09 |
| `gtapcour_28x3` | ft | nefetr | 8 | 1.6e-03 `p_VXMD_L(sgp,EU,MOR)` | 3.3e-06 `VTWR(0, 8, 2, 2)` | within | 0.09 |
| `gtapcour_28x3` | ft | neuntr | 8 | 1.3e-03 `qtmfsd(srv,sgp,EU,MOR)` | 4.4e-06 `VIFM(17, 6, 2)` | within | 0.09 |
| `gtapcour_28x3` | ml | enfenr | 8 | 1.0e-04 `p_VXMD_L(btp,MOR,ROW)` | 2.5e-06 `VST(0, 0)` | within | 0.09 |
| `gtapcour_28x3` | ml | enfetr | 8 | 9.9e-05 `qxs(btp,MOR,ROW)` | 2.6e-06 `VST(0, 2)` | within | 0.09 |
| `gtapcour_28x3` | ml | enuntr | 8 | 1.0e-04 `qxw(mvt,MOR)` | 2.6e-06 `VST(0, 2)` | within | 0.10 |
| `gtapcour_28x3` | ml | nefenr | 8 | 1.5e-04 `qxs(btp,MOR,ROW)` | 2.8e-06 `VST(0, 1)` | within | 0.10 |
| `gtapcour_28x3` | ml | nefetr | 8 | 2.1e-04 `p_VIMS_L(btp,MOR,ROW)` | 2.7e-06 `VST(0, 1)` | within | 0.10 |
| `gtapcour_28x3` | ml | neuntr | 8 | 1.3e-04 `p_VXMD_L(btp,MOR,ROW)` | 2.8e-06 `VXMD(4, 2, 0)` | within | 0.09 |
| `gtapcour_28x3` | prod | enfenr | 8 | 8.9e-06 `qfm(wal,for,MOR)` | 4.0e-06 `VDFA(22, 13, 1)` | within | 0.09 |
| `gtapcour_28x3` | prod | nefenr | 8 | 7.0e-06 `qfm(wal,oag,MOR)` | 4.0e-06 `VDFA(9, 20, 1)` | within | 0.09 |
| `gtapcour_3x3` | ft | enfenr | 8 | 1.3e-05 `qtmfsd(svces,mnfcs,EU,USA)` | 1.4e-06 `VIPA(1, 0)` | within | 0.17 |
| `gtapcour_3x3` | ft | nefenr | 8 | 6.0e-06 `qtmfsd(svces,mnfcs,EU,USA)` | 1.1e-06 `VXMD(0, 0, 2)` | within | 0.05 |
| `gtapcour_3x3` | ml | enfenr | 8 | 2.7e-05 `qxs(food,USA,ROW)` | 1.1e-06 `VIGA(1, 0)` | within | 0.05 |
| `gtapcour_3x3` | ml | nefenr | 8 | 1.6e-05 `qfm(food,CGDS,USA)` | 1.1e-06 `VIMS(1, 0, 2)` | within | 0.04 |
| `gtapcour_3x3` | prod | enfenr | 8 | 4.3e-06 `qtmfsd(svces,food,USA,EU)` | 1.2e-06 `VTWR(0, 1, 0, 2)` | within | 0.04 |
| `gtapcour_3x3` | prod | nefenr | 8 | 2.4e-06 `qfm(food,mnfcs,USA)` | 1.1e-06 `VIMS(1, 0, 2)` | within | 0.05 |
| `gtapcour_10x10` | ft | enfenr | 8 | 4.3e-02 `qxs(CLG,E_U,CHN)` | 2.7e-06 `VXMD(4, 2, 6)` | within | 0.41 |
| `gtapcour_10x10` | ft | nefenr | 8 | 4.6e-02 `qxs(CLG,E_U,CHN)` | 3.0e-06 `VXMD(4, 2, 6)` | within | 0.10 |
| `gtapcour_10x10` | ml | enfenr | 8 | 9.4e-05 `p_VXMD_L(CLG,E_U,CHN)` | 2.2e-06 `VXWD(2, 3, 4)` | within | 0.09 |
| `gtapcour_10x10` | ml | nefenr | 8 | 9.2e-05 `qtmfsd(Services,CLG,ROW,CHN)` | 2.7e-06 `VDFM(6, 3, 5)` | within | 0.08 |
| `gtapcour_10x10` | prod | enfenr | 8 | 4.9e-06 `qfm(I_S,CGDS,CHN)` | 2.6e-06 `VXWD(4, 4, 0)` | within | 0.08 |
| `gtapcour_10x10` | prod | nefenr | 8 | 3.8e-06 `qfm(CLG,CGDS,CHN)` | 2.5e-06 `VXMD(8, 5, 0)` | within | 0.08 |

A percent cell is judged as a level: within 1e-05 of `1 + x/100`, or within 0.0001 points below -90 %.
<!-- matrix:end -->

## Consecutive periods

Two shocks one after the other (MAR-290 part 4). Period 1 writes the database
it leaves: the updated values, plus `CVR` and `SCAL`. Period 2 runs on that
database, calibrated again, as RunGTAP does when a run reads another run's
`updated.har` (`gtapcour.periods.chain_run`).
GEMPACK's side is gtapcour.exe at 20-40-60, with its period 2 solved on its own
period-1 data (`data/gtapcour_periods/`). Each row compares period 2 cell by
cell, at the same bounds as the table above. The chain: the EU removes its
tariffs on six CHN goods (`ft`), then productivity in CHN rises 2 % (`prod`).

<!-- chains:begin -->
| Dataset | Shocks (period 1 → 2) | Closure | Hermite nodes | Worst percent cell of period 2 (points) | Worst updated value of period 2 (relative, bound 1e-05) | Status | Minutes (both periods) |
|---|---|---|---|---|---|---|---|
| `gtapcour_10x10` | ft → prod | enfenr | 8 | 3.5e-06 `viwcif(AGR,CHN)` | 2.7e-06 `VXMD(4, 2, 6)` | within | 0.17 |
| `gtapcour_10x10` | ft → prod | nefenr | 8 | 8.0e-06 `qfm(AGR,CGDS,CHN)` | 3.0e-06 `VXMD(4, 2, 6)` | within | 0.16 |
<!-- chains:end -->

## Documented choices

- **The five FTA runs compare with RunGTAP's own program at Gragg 40-80-120**:
  at 20-40-60 GEMPACK's own step error is 5.4e-3 points on
  `qxs(sgp,EU,MOR)`.
- **On Pyomo** (the default backend) the FTA runs walk 8 and 16 steps, and one
  cell, `qiw(sgp,MOR)`, is held to 1.5e-3 points: our step error there. On JAX
  (this table) they walk 16 and 32 steps and pass with no exception.

The tests that enforce this table: `tests/templates/gtapcour/test_gtapcour_parity.py`
and `tests/family/test_gtapcour_gempack_parity.py` (three runs in CI, the rest
marked `slow`).
The chains are enforced by `tests/family/test_gtapcour_periods_parity.py`
(enfenr in CI, nefenr marked `slow`).
