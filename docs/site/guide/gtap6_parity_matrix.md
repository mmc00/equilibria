# GTAP 6.2 parity matrix

<!-- The table between the markers is generated: do not edit it by hand.
     Regenerate: PYTHONPATH=src:. python scripts/gtap6/parity_matrix.py -->

Every recorded GEMSIM run of Purdue's GTAP 6.2 (5 shocks x 2 closures x 3
datasets), run through {py:func}`equilibria.gtap6.replicate` and compared with
GEMSIM cell by cell: every percent and Divisia cell of all 234 variables of
`sl4dump.har` within 1e-4 points, and every value of `updated.har` within 1e-5
relative (the HAR is float32). `(change)` and `(linear,change)` variables are
compared but have no bound yet. The shocks: `numeraire` (`pfactwld` +10 %),
`tariff` (`tms`), `prod` (`aoall`), `endow` (`qo` of an endowment) and `exptax`
(`txs`); the closures: `std` and `unemp` ({doc}`gtap6_quickstart`, Step 4).

How to read a row: the worst cell is the largest gap between our result and
GEMSIM's over the whole run; *within* means no cell of the run is past its
bound.

<!-- matrix:begin -->
| Dataset | Shock | Closure | GEMSIM | Backend | Worst percent cell (points, bound 0.0001) | Worst updated value (relative, bound 1e-05) | Status | Minutes | Notes |
|---|---|---|---|---|---|---|---|---|---|
| gtap6_3x3 | endow | std | Gragg 2-4-6 | pyomo | 7.2e-06 `qxs(Mnfcs,EU_28,ROW)` | 9.8e-07 `VXWD(1, 0, 1)` | within | 0.0 |  |
| gtap6_3x3 | endow | unemp | Gragg 2-4-6 | pyomo | 3.1e-06 `qtmfsd(Svces,Mnfcs,EU_28,USA)` | 1.1e-06 `VTWR(0, 1, 0, 1)` | within | 0.0 |  |
| gtap6_3x3 | exptax | std | Gragg 2-4-6 | pyomo | 7.9e-07 `qxs(Mnfcs,ROW,EU_28)` | 9.8e-07 `VTWR(0, 1, 0, 1)` | within | 0.0 |  |
| gtap6_3x3 | exptax | unemp | Gragg 2-4-6 | pyomo | 9.6e-07 `qtmfsd(Svces,Mnfcs,ROW,EU_28)` | 1.1e-06 `VTWR(0, 1, 0, 1)` | within | 0.0 |  |
| gtap6_3x3 | numeraire | std | Gragg 2-4-6 | pyomo | 1.1e-06 `qtmfsd(Svces,Mnfcs,USA,EU_28)` | 9.0e-07 `VTWR(0, 1, 0, 1)` | within | 0.0 |  |
| gtap6_3x3 | numeraire | unemp | Gragg 2-4-6 | pyomo | 1.0e-06 `qxs(Food,USA,EU_28)` | 9.1e-07 `VTWR(0, 1, 0, 1)` | within | 0.0 |  |
| gtap6_3x3 | prod | std | Gragg 2-4-6 | pyomo | 3.2e-06 `vxwfob(Food,USA)` | 9.7e-07 `VTWR(0, 1, 0, 2)` | within | 0.0 |  |
| gtap6_3x3 | prod | unemp | Gragg 2-4-6 | pyomo | 4.7e-06 `qxs(Mnfcs,USA,EU_28)` | 8.8e-07 `VXMD(0, 1, 0)` | within | 0.0 |  |
| gtap6_3x3 | tariff | std | Gragg 2-4-6 | pyomo | 1.1e-05 `qxs(Food,EU_28,ROW)` | 9.7e-07 `VTWR(0, 1, 0, 1)` | within | 0.0 |  |
| gtap6_3x3 | tariff | unemp | Gragg 2-4-6 | pyomo | 1.6e-05 `qxs(Food,EU_28,ROW)` | 9.7e-07 `VTWR(0, 1, 0, 1)` | within | 0.0 |  |
| gtap6_10x7 | endow | std | Gragg 2-4-6 | pyomo | 6.7e-06 `qxs(Textiles,EU_28,USA)` | 3.4e-06 `VTWR(0, 0, 5, 4)` | within | 0.3 |  |
| gtap6_10x7 | endow | unemp | Gragg 2-4-6 | pyomo | 4.3e-06 `qtmfsd(Svces,Rice,EU_28,ROW)` | 3.4e-06 `VTWR(0, 0, 5, 4)` | within | 0.2 |  |
| gtap6_10x7 | exptax | std | Gragg 2-4-6 | pyomo | 2.1e-06 `qxs(Manuf,IND,CHN)` | 3.5e-06 `VTWR(0, 0, 5, 4)` | within | 0.2 |  |
| gtap6_10x7 | exptax | unemp | Gragg 2-4-6 | pyomo | 7.0e-07 `qxs(Manuf,IND,CHN)` | 3.3e-06 `VTWR(0, 0, 5, 4)` | within | 0.2 |  |
| gtap6_10x7 | numeraire | std | Gragg 2-4-6 | pyomo | 3.8e-06 `qtmfsd(Svces,Rice,SSA,EU_28)` | 3.2e-06 `VTWR(0, 0, 5, 4)` | within | 0.2 |  |
| gtap6_10x7 | numeraire | unemp | Gragg 2-4-6 | pyomo | 3.9e-06 `qxs(Rice,SSA,EU_28)` | 3.2e-06 `VTWR(0, 0, 5, 4)` | within | 0.2 |  |
| gtap6_10x7 | prod | std | Gragg 2-4-6 | pyomo | 2.9e-06 `qxs(Textiles,CHN,USA)` | 3.5e-06 `VTWR(0, 0, 5, 4)` | within | 0.2 |  |
| gtap6_10x7 | prod | unemp | Gragg 2-4-6 | pyomo | 3.2e-06 `qxs(Rice,SSA,ROW)` | 3.3e-06 `VTWR(0, 0, 5, 4)` | within | 0.3 |  |
| gtap6_10x7 | tariff | std | Gragg 2-4-6 | pyomo | 3.5e-05 `qxs(FoodProc,EU_28,JPN)` | 3.4e-06 `VTWR(0, 0, 5, 4)` | within | 0.2 |  |
| gtap6_10x7 | tariff | unemp | Gragg 2-4-6 | pyomo | 2.8e-05 `qxs(FoodProc,EU_28,JPN)` | 3.5e-06 `VTWR(0, 0, 5, 4)` | within | 0.3 |  |
| gtap6_20x41 | endow | std | Gragg 2-4-6 | family | 6.2e-06 `qxs(Compu,EU_28,CAN)` | 2.2e-06 `VIMS(8, 2, 19)` | within | 2.3 | 61 VIWS cells vs VXWD + margins |
| gtap6_20x41 | endow | unemp | Gragg 2-4-6 | family | 5.7e-06 `qtmfsd(Services,Compu,EU_28,COL)` | 2.3e-06 `VTWR(0, 4, 2, 19)` | within | 2.1 | 61 VIWS cells vs VXWD + margins |
| gtap6_20x41 | exptax | std | Gragg 2-4-6 | family | 1.2e-06 `qtmfsd(Services,Chem,USA,EU_28)` | 2.0e-06 `VIMS(4, 2, 19)` | within | 2.0 | 61 VIWS cells vs VXWD + margins |
| gtap6_20x41 | exptax | unemp | Gragg 2-4-6 | family | 4.4e-07 `qtmfsd(Services,Chem,ZAF,EU_28)` | 2.1e-06 `VTWR(0, 4, 2, 19)` | within | 2.1 | 61 VIWS cells vs VXWD + margins |
| gtap6_20x41 | numeraire | std | Gragg 2-4-6 | family | 4.4e-06 `qtmfsd(Services,Compu,COL,MEX)` | 2.1e-06 `VTWR(0, 4, 2, 19)` | within | 2.1 | 61 VIWS cells vs VXWD + margins |
| gtap6_20x41 | numeraire | unemp | Gragg 2-4-6 | family | 4.4e-06 `qtmfsd(Services,Compu,COL,MEX)` | 2.1e-06 `VTWR(0, 4, 2, 19)` | within | 1.9 | 61 VIWS cells vs VXWD + margins |
| gtap6_20x41 | prod | std | Gragg 2-4-6 | family | 6.3e-06 `qiw(ElMaEq,MEX)` | 2.1e-06 `VIMS(8, 2, 19)` | within | 1.9 | 61 VIWS cells vs VXWD + margins |
| gtap6_20x41 | prod | unemp | Gragg 2-4-6 | family | 7.3e-06 `qiw(ElMaEq,MEX)` | 2.0e-06 `VTWR(0, 4, 2, 19)` | within | 2.1 | 61 VIWS cells vs VXWD + margins |
| gtap6_20x41 | tariff | std | Gragg 20-40-60 | family | 5.8e-05 `qiw(Otherm,CHN)` | 2.7e-06 `VXWD(7, 3, 25)` | within | 2.0 | 61 VIWS cells vs VXWD + margins |
| gtap6_20x41 | tariff | unemp | Gragg 20-40-60 | family | 6.0e-05 `qiw(Otherm,CHN)` | 2.3e-06 `VTWR(0, 4, 2, 19)` | within | 2.0 | 61 VIWS cells vs VXWD + margins |
<!-- matrix:end -->

## Three documented choices

- **The 20x41 tariff runs compare with GEMSIM at Gragg 20-40-60**, not 2-4-6:
  at 2-4-6 GEMSIM's own step error reaches 2e-3 points in the smallest cells
  (our result matches its finer run).
- **In 10x7 tariff unemp, `qfd(Textiles,Crops,JPN)` is held to the reference's
  Gragg 16-32-64 value**: at 2-4-6 the reference is off by 1.3e-4 points on that
  small cell, and its 4-8-16, 8-16-32 and 16-32-64 runs land within 9e-9 points
  of our result (`CELL_EXCEPTIONS` in `equilibria.templates.gtap6.parity`).
- **VIWS is compared against VXWD + margins** in 20x41, where the HAR breaks
  that identity of the TABLO (the levels model enforces it).

The tests that enforce this table: `tests/templates/gtap6/test_gtap6_parity.py`
(3x3 and 10x7 in CI on Pyomo, 20x41 locally on JAX, marked `slow`).
