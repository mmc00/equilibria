# GTAP Cournot (GTAPCOUR) as a levels blocks template design

## Context

### The model and the reference

`gtapcour.tab` (4195 lines) is GTAP 6.1 plus a Cournot module (lines 3938-4195):
261 variables, 225 equation blocks (GEMSIM: 35 thousand scalar equations
uncondensed, 7278 condensed). Against gtap6's `gtap.tab` 6.2 it adds 4 sets
(OLIG_COMM from `OLIG(i) > 0`, NOLI_COMM = TRAD - OLIG, NOLI_SECT = NOLI_COMM +
CGDS), 18 variables (CV_RATIO, SCALE, CDR, VXMD_L, VIMS_L, VOM_L, VDM_L, VIM_L,
ZETA, DELAST, AC_MARKUP, MC_MARKUP in levels; voutput, qof, firms, entryslack,
mkupslack, oscale in percent) and 20 equations, and drops 5. The `.sti` is the
same as gtap6's (9 omitted, 60 backsolved, none substituted).

The data is `gtapcour_28x3` (Morocco, EU, ROW; 28 goods, 15 of them
oligopolies: mtp, vof, drp, sgp, ofp, btp, txt, wal, wdp, pap, chm, mmp, mvt,
lmn, omn). The reference is GEMSIM (`gemsim_<run>/`, Gragg 20-40-60); the
RunGTAP executable's records (`gempack_<run>/`) are a cross-check: they differ
from GEMSIM by up to 3.9e-5 on qfm and DTBAL and 5.4e-4 on the welfare
decomposition headers.

### 6.1 against 6.2 outside the Cournot module

Read statement by statement (sum order, brackets and comments ignored):

| item | 6.1 (gtapcour) | 6.2 (gtap6) | here |
|---|---|---|---|
| OUTPUTPRICES | replaced by NOLIGPRICES (NOLI_SECT) and SUPPLYPRICES (OLIG) | `PS = TO PM` | `@overwrite` of `TaxWedges` |
| TOUTRATIO | adds `VOA p_AC_MARKUP` on OLIG | | same levels form `TOUT = sum (PM - PS) QO`: no change |
| SVA | no default (0/0 = 0 on CGDS) | SVADEFAULT | only pva(CGDS), excluded by its zero base |
| SX_IR, NMRG cells | denominator without VST | with VST | gtapcour report copy |
| CNTalleffir | over TRAD, one equation | over DEMD, two | gtapcour report copy |
| EV_DECOMPOSITION dpar | sign `+` | `-` | gtapcour report copy (0 in every run) |
| quantity indices `q = v - p` | | `V q = sum V_i q_i` | same linear system: gtap6's post-steps |
| del_taxr ratio equations | rearranged | | none |

None of gtap6's three in-solve Divisia rows (PRIMFACTPRWLD, PHHLDINDEX,
SAVEPRICE) changes. `del_ttaxr` (DTAXRATIO) is exogenous in the `tr` closures,
so it needs an in-solve row; gtap6 computes the `del_*` only as post-steps.

## Approach

### Template on gtap6's blocks

`Gtapcour(dataset="gtapcour_28x3", closure=...)` is a `ModelTemplate` that
builds gtap6's block stack (the five `LeafTree` nests, `CDEDemand`,
`Shifters`, `FirmLinks`, `TaxWedges`, `BilateralPrices`, `TradeMargins`,
`GoodsMarkets`, `RegionalHousehold`, `GlobalBank`, `DivisiaRows`) and adds:

- `TaxWedges` by `@overwrite` (ADR-0004): `e_ps` is `PS AC_MARKUP = TO PM` on
  (OLIG, REG) and gtap6's `PS = TO PM` elsewhere.
- `PerceivedElasticity`, `Cournot` and `TaxRatio` (below).

The loader wraps `load_gtap6` and reads `OLIG` (`default.prm`, RLFULL, #319),
`CVR` and `SCAL` (`basedata.har`). The calibration wraps gtap6's and changes
one thing: on oligopoly cells the output-tax power is
`TO0 = AC_MARKUP0 VOA/VOM` (0.9987 to 1.0009 for Morocco), because Morocco's
apparent output tax in the data is the markup (VOM/VOA tracks AC_MARKUP within
1.3e-3), not a tax. EU and ROW are calibrated at zero profits, so there
`TO0 = VOA/VOM` as in gtap6.

If a gtap6 function cannot be wrapped (a hook is missing), the hook is a
separate gtap6 delta with gtap6's own suite, not an edit hidden in this change.

### The levels forms of the Cournot module

Every Cournot equation integrates to an exact levels identity under the 17
runs' closures. Checked against all 17 GEMSIM runs (levels rebuilt from base
data and `updated.har`): every identity holds to 2.6e-8 to 9.5e-7, except
three at 2.9e-6, which are GEMSIM's float32 output of tiny SCALE values (the
`sl4dump`-only form holds to 1.6e-8).

| TABLO equation | levels form | block |
|---|---|---|
| E_ZETA | `ZETA = sum_s [PM QXS(r,s)/(PM QO)] [PMS QXS(r,s)/(sum_k PMS QXS(k,s) + PM(s) QDS(s))] + [QDS/QO] [PM QDS/(PIM QIM + PM QDS)]` | PerceivedElasticity |
| E_DELAST | `DELAST = ESUBD + (1 - ESUBD) ZETA` (needs ESUBD = ESUBM, true in the data) | PerceivedElasticity |
| E_SCALE | `CDR (1 + SCALE) = SCALE` | Cournot |
| CDR_SCALE | `SCALE QOF = S0` | Cournot |
| OUTPUT_FIRM | `QOF FIRMS = QO/QO0` | Cournot |
| UPD_CVRATIO | `CV FIRMS = CV0 + MKUPSLACK` (exact at MKUPSLACK = 0) | Cournot |
| E_AC_MARKUP | `ACM (1 + SCALE)(1 - CV/DELAST) = 1` | Cournot |
| E_MC_MARKUP | `MCM = (1 + SCALE) ACM` | Cournot |
| CONSTANT_PROFITS | `ACM = ACM0 ENTRYSLACK` | Cournot |
| O_SCALE | `AOALL = OSCALE (1 + S0) QOF/(QOF + S0)` (exact at OSCALE = 1) | Cournot |
| SUPPLYPRICES | `PS ACM = TO PM` | TaxWedges (`@overwrite`) |
| DTAXRATIO | `DEL_TTAXR = TTAX/Y - (TTAX/Y)_check` | TaxRatio |
| E_p_VXMD_L ... E_p_VIM_L, OUTPUT | `VXMD_L = PM QXS` and so on | post-steps (reports) |

Base normalisation: `FIRMS0 = QOF0 = 1`, so `QOF FIRMS = QO/QO0`. The
derivations:

- **CONSTANT_PROFITS**: `FCOSTSHR/(1 - PROFITSHR) = CDR`, and with CDR_SCALE
  `p_MC_MARKUP = p_AC_MARKUP - CDR qof`, so the row reads
  `p_AC_MARKUP = entryslack`. With entry (ENTRYSLACK fixed) the markup over
  average cost, and with it the profit share, stays constant (constant
  profits, not zero profits); without entry (FIRMS fixed) the row defines
  ENTRYSLACK.
- **O_SCALE**: with OSCALE fixed, `d ln AO = SCALE d ln(QVA/FIRMS)`; with
  ESUBT = 0 and the value-added shifters unshocked, `QVA ∝ QO/AO`, which
  integrates to `AO = (1 + S0) QOF/(QOF + S0 QOF0)`: output per unit of input
  when inputs per firm are a fixed cost plus a constant marginal cost.
  `AO = AOSEC AOREG AOALL` (gtap6's `Shifters`), and AOSEC and AOREG stay at 1
  on oligopoly cells (guarded), so the row is written on AOALL.
- **TOUTRATIO**: `TOUT = sum_PROD (PM - PS) QO` already carries the oligopoly
  rent ("markups may be equivalently represented as a tax"), so gtap6's
  `RegionalHousehold.tout` is right as it is.

### The shared `Cournot` block (`equilibria.blocks.competition`)

A Cournot oligopoly with a fixed cost, on an owner set of (sector, region)
cells. It knows nothing of GTAP. The template names its inputs: the sector's
output quantity (`QO`), the perceived demand elasticity (`DELAST`) and the
productivity shifter that the scale economies drive (`AOALL`).

- Variables (10): FIRMS, QOF, SCALE, CDR, CV, ACM, MCM, ENTRYSLACK, MKUPSLACK,
  OSCALE.
- Rows (8): `e_cdr`, `e_scale`, `e_qof`, `e_cv`, `e_acm`, `e_mcm`, `e_entry`,
  `e_oscale`.
- Squareness: every closure fixes 3 (OSCALE, MKUPSLACK, and FIRMS or
  ENTRYSLACK), and the block frees the productivity shifter on its cells
  (AOALL(OLIG) is endogenous in every run): 10 - 3 + 1 = 8 free for 8 rows.
- Parameters: S0 (`SCAL`), CV0 (`CVR`), ACM0 (from the rows at base).
- Guards: a shock on OSCALE or MKUPSLACK raises (their rows are exact only at
  their base value); a template's own guards check its technology (gtapcour:
  ESUBT = 0 on oligopoly sectors; no shock on AOSEC, AOREG or the value-added
  shifters of an oligopoly cell).
- PROFITSHR is negative in 8 of Morocco's 15 oligopolies (losses), so no
  profit-type level gets a lower bound of 0.

### gtapcour blocks

- `PerceivedElasticity` on (OLIG, REG): ZETA and DELAST (2 variables, 2
  rows), from gtap6's PM, QO, QXS, PMS, QDS, PIMT and QIMT. Guard: ESUBD = ESUBM
  on oligopoly goods. GTAP-specific: the shares come from its Armington
  structure.
- `TaxRatio` on REG: DEL_TTAXR with `TTAX/Y = R0 + DEL_TTAXR`, R0 the `check`
  ratio and TTAX the sum of the eight tax revenues. Free in `nr`; fixed in `tr`,
  where TP is free.

### Closures

Every run is `Exogenous ... ; Rest Endogenous;` with no `swap`. Common part:
34 whole variables (gtap6's std less `aoall` and `qo`), `oscale` and
`mkupslack` (all cells), and `aoall(NOLI_SECT,REG)` (42 cells). Then:

| code | adds |
|---|---|
| en (entry) | `entryslack` (45) |
| ne (no entry) | `firms` (45) |
| fe (full employment) | `qo(ENDW_COMM,REG)` (15) |
| un (unemployment) | `qo(ENDW_COMM,NMOR_REG)`, `qo(NUSK_COMM,MOR_REG)`, `pfactreal(USKL_COMM,MOR_REG)` |
| nr (no tax replacement) | `tp` (3) |
| tr (tax replacement) | `del_ttaxr` (3) |

Six closures are recorded: enfenr, enfetr, enuntr, nefenr, nefetr, neuntr.
`gtapcour/cmf.py` accepts exactly these and rejects any other. The sets in the
lists come from `xset` and `xsubset` lines (`MOR_REG`, `NMOR_REG`, `EU_REG`,
`MNFC_COMM`, `PFOD_COMM`, `USKL_COMM`, `NUSK_COMM`...), set differences and
the TABLO's data-defined sets: the shared `equilibria.babel.gempack.cmf`
reader learns them. The closure test types the six cell sets by hand. In the
`un` closures `ppriv` stays in the solve (the real wage `pfactreal` of
UnSkLab in MOR), as in gtap6's unemp.

### Runs and shocks

| run(s) | closure | shock |
|---|---|---|
| ft{ne,en}{fe,un}{nr,tr} (5) | as named | FTA: `tms(i,"EU","MOR")`, 9 manufactures and 6 processed foods (-8.35 to -57.45) |
| ml{ne,en}{fe,un}{nr,tr} (6) | as named | multilateral: `tms(TRAD,REG,REG)` -30 % of the power (252 cells, 64 of them 0) |
| prod_{en,ne}fenr | en/ne, fe, nr | `aoall(NOLI_SECT,"MOR") = uniform 2` |
| endow_{en,ne}fenr | en/ne, fe, nr | `qo("Capital","MOR") = 5` |
| exptax_{en,ne}fenr | en/ne, fe, nr | `txs(MNFC_COMM,"MOR","EU") = uniform 2` |

These are four instruments (tms, txs, aoall, qo) in six closures. The moves
are large: firms up to +61.5 %, SCALE up to 70 %, tms -57 %, tp up to +10 %.
The step count K of gtap6's path recipe is measured on these runs, not
assumed.

### Comparison

Against `sl4dump.har` (percent changes on our solved `check` level; `(change)`
variables as ordinary changes; `(linear,change)` as path sums) and
`updated.har` (gtap6's 25 value headers plus `CVR` and `SCAL`). The header
order differs from gtap6's, so the parity map works by header name, and the
five truncated `CNTtech_*` names are mapped by shape. Cells with zero base
data are excluded and counted.

## Alternatives considered

- **A copy of gtap6 edited to 6.1.** It is the shortest path, but it would
  duplicate 1500 lines of blocks that do not change. Rejected.
- **One shared block with ZETA and DELAST inside.** It is simpler now, but it
  only serves models with GTAP's trade structure. Rejected (maintainer,
  2026-12-04).
- **A version switch in gtap6's reports and `RegionalHousehold`.** It would
  touch the gtap6 area for three report forms and one row. Rejected
  (maintainer, 2026-12-04): gtapcour-only copies.
- **Stepped (Tornqvist) rows for MKUPSLACK and OSCALE**, so that they can be
  shocked. No run shocks them, and the closed forms are exact when they are
  fixed. Rejected: a shock raises.

## Verification

- Step 3 of `gempack-to-blocks` first: the whole levels system in numpy
  (scratchpad), solved for the 17 runs and compared with GEMSIM, before any
  block.
- Rows-at-base tests for `Cournot`, `PerceivedElasticity` and `TaxRatio`
  (written before the blocks), and the shared block on a second, non-GTAP toy
  owner set.
- The closure test with the six cell sets typed by hand; free = rows in every
  closure; every GTAPCOUR row exact at base (gtap6's float32 rows keep their
  base residual, 1.2e-6 on income, and `check` absorbs it as in gtap6).
- The shock tests: a shock on an endogenous cell, a no-op shock and a shock on
  OSCALE or MKUPSLACK raise.
- The measurement of all 17 runs at a clean SHA (time and memory per run,
  worst gap per variable, excluded cells counted). The first run is timed
  under caps before the rest: past 3 minutes on Pyomo (ADR-0014), the
  measurement moves to JAX.
- SIMPLE's and gtap6's Command-file tests after the reader change.

## Task plan

1. Step 3: numpy scratch solve of the 17 runs against GEMSIM (no PR).
2. The Command-file reader learns `xset`, `xsubset` and set differences
   (area `data`).
3. The `Cournot` block with its rows-at-base tests (TDD).
4. The template: loader, calibration, `@overwrite TaxWedges`,
   `PerceivedElasticity`, `TaxRatio`, closures, shocks.
5. Reports (gtap6's post-steps, the 6.1 copies, the Cournot reports), the
   parity map and the measurement of the 17 runs; the maintainer sets the
   tolerance.
6. Parity tests, CI groups, codecov component, docs, door, spec sync and
   archive; handoff to `port-to-jax`.

## Decisions (maintainer, 2026-12-04)

1. The parity reference is GEMSIM; the RunGTAP records are a cross-check.
2. All 17 runs on 28x3. Measure the Pyomo time first; past 3 minutes, debug
   what fits on Pyomo and measure on JAX.
3. The three 6.1 report forms are gtapcour-only copies; gtap6 is not touched.
4. `del_ttaxr` is a new block; gtap6 is not touched.
5. A shock on `mkupslack` or `oscale` raises.
6. The shared Command-file reader learns `xset` and `xsubset`.
7. The step count is measured, not assumed.
8. Morocco's oligopoly output tax is calibrated as `TO0 = AC_MARKUP0 VOA/VOM`.
9. The Cournot block is shared, in `equilibria.blocks`, and holds only the
   Cournot core; the perceived elasticity (`ZETA`, `DELAST`) is a gtapcour
   block.
