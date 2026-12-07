# GTAPCOUR parity matrix

<!-- The table between the markers is generated: do not edit it by hand.
     Regenerate: PYTHONPATH=src:. python scripts/gtapcour/parity_matrix.py -->

Every recorded GEMPACK run of RunGTAP's GTAPCOUR on `gtapcour_28x3`, run through
{py:func}`equilibria.gtapcour.replicate` on JAX and compared with GEMPACK cell by
cell: all 252 variables of `sl4dump.har`, and every value of `updated.har`
within 1e-5 relative. `(change)` and `(linear,change)` variables are compared
but have no bound yet. The shocks: `endow`, `exptax` and `prod` (as in
{doc}`gtap6_parity_matrix`), `ft` (the Morocco-EU free-trade area) and `ml`
(multilateral liberalisation); the closures: the six of
{doc}`gtapcour_quickstart`, Step 3.

How to read a row: the worst cell is the largest gap between our result and
GEMPACK's over the whole run; *within* means no cell of the run is past its
bound.

<!-- matrix:begin -->
| Shock | Closure | Steps (K/2K) | Worst percent cell (points) | Worst updated value (relative, bound 1e-05) | Status | Minutes |
|---|---|---|---|---|---|---|
| endow | enfenr | 4/8 | 1.9e-05 `p_VIMS_L(mvt,MOR,ROW)` | 4.1e-06 `VTWR(0, 8, 2, 2)` | within | 0.30 |
| endow | nefenr | 4/8 | 5.3e-06 `pfe(NatRes,for,MOR)` | 3.7e-06 `VIFM(21, 26, 1)` | within | 0.13 |
| exptax | enfenr | 4/8 | 7.9e-06 `p_VXMD_L(wal,MOR,EU)` | 3.9e-06 `VIFM(21, 26, 1)` | within | 0.13 |
| exptax | nefenr | 4/8 | 6.9e-06 `qfm(wal,wdp,MOR)` | 4.1e-06 `VIFM(8, 26, 2)` | within | 0.18 |
| ft | enfenr | 16/32 | 3.0e-04 `qxs(sgp,EU,MOR)` | 4.3e-06 `VDFA(18, 23, 0)` | within | 0.59 |
| ft | enfetr | 16/32 | 2.2e-03 `qxs(sgp,EU,MOR)` | 3.2e-06 `VDFA(18, 23, 0)` | within | 0.57 |
| ft | nefenr | 16/32 | 1.1e-03 `qxs(sgp,EU,MOR)` | 2.7e-06 `VST(0, 1)` | within | 0.55 |
| ft | nefetr | 16/32 | 1.6e-03 `p_VXMD_L(sgp,EU,MOR)` | 3.3e-06 `VTWR(0, 8, 2, 2)` | within | 0.55 |
| ft | neuntr | 16/32 | 9.8e-04 `p_VXMD_L(sgp,EU,MOR)` | 4.4e-06 `VIFM(17, 6, 2)` | within | 0.56 |
| ml | enfenr | 4/8 | 1.8e-04 `qxw(btp,MOR)` | 2.4e-06 `VST(0, 0)` | within | 0.13 |
| ml | enfetr | 4/8 | 2.8e-04 `qxw(btp,MOR)` | 2.5e-06 `VST(0, 2)` | within | 0.13 |
| ml | enuntr | 4/8 | 2.4e-04 `qxw(btp,MOR)` | 2.6e-06 `VST(0, 2)` | within | 0.15 |
| ml | nefenr | 4/8 | 4.0e-04 `qxw(btp,MOR)` | 2.8e-06 `VST(0, 1)` | within | 0.15 |
| ml | nefetr | 4/8 | 5.1e-04 `qxw(btp,MOR)` | 2.7e-06 `VST(0, 1)` | within | 0.14 |
| ml | neuntr | 4/8 | 3.3e-04 `qxw(btp,MOR)` | 2.8e-06 `VXMD(4, 2, 0)` | within | 0.15 |
| prod | enfenr | 4/8 | 8.9e-06 `qfm(wal,for,MOR)` | 4.0e-06 `VDFA(22, 13, 1)` | within | 0.12 |
| prod | nefenr | 4/8 | 8.0e-06 `qfm(wal,for,MOR)` | 4.0e-06 `VDFA(9, 20, 1)` | within | 0.12 |

A percent cell is judged as a level: within 1e-05 of `1 + x/100`, or within 0.0001 points below -90 %.
<!-- matrix:end -->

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
