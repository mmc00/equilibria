# Purdue GTAP 6.2 as a levels blocks template design

## Summary for the maintainer

**What.** Port GTAP 6.2 (`data/gtap6/gempack_purdue62/gtap.tab`, linearised
TABLO, condensed by `gtap.sti`) to an equilibria blocks template on Pyomo, in
levels, that matches the recorded GEMSIM runs cell by cell: 5 shocks (numeraire,
tariff, prod, endow, exptax) x 2 closures (std, unemp) x 3 datasets
(`gtap6_3x3`, `gtap6_10x7`, `gtap6_20x41`), 30 runs.

**How big.** 210 equations, 243 variables (9 omitted by the condensation, 234
reported in `sl4dump.har`), 15 `(change)` and 47 `(linear,change)` variables.
In levels: about 830 variables on 3x3, 10 000 on 10x7 and 325 000 on 20x41.

**Feasibility, measured.** A throwaway numpy/scipy levels model (scratchpad, not
template code) of every equation below solves all 10 runs of `gtap6_3x3` and
matches GEMSIM in 198 of the 232 non-trivial headers: worst **1.13e-5
percentage points** on percent variables (a `qxs` cell that moves 51 %; 7.5e-8
relative in level), `updated.har` within **5.4e-7 relative**, value changes (EV,
EV_ALT, CNT*, DTBAL) within 6e-5 relative. Two runs of `gtap6_10x7` give the
same (1.2e-5 points). The remaining gaps do not move when the path is refined
(K = 2 to 32): they are GEMSIM's accuracy and float32 output, not ours.

**The one new thing.** GTAP's numeraire (`pfactwld`), the unemp closure's real
wage (`pfactreal = pm - ppriv`) and the saving price (`psave`) are **Divisia
indices**: value-weighted sums whose weights are recomputed every step. They
have no end-point levels form, and two of them sit inside the solve, not after
it. End-point substitutes miss by 6.8e-3 points (every nominal variable,
endow_std), 1.2e-4 points (real variables, endow_unemp) and 2e-2 points on
utility (prod_std, psave). Walking the shock in K levels solves, with those rows
written as Tornqvist increments from the previous point, and a Richardson step
over K and 2K, closes them to GEMSIM's accuracy from K = 2.

**Decisions for the maintainer** are in "Open questions" at the end. No
tolerance is proposed here.

## Context

### The reference

- `gtap.tab` (4065 lines, CRLF): sets REG, TRAD_COMM, MARG_COMM (subset),
  NMRG_COMM, CGDS_COMM, ENDW_COMM, PROD_COMM = TRAD + CGDS, DEMD_COMM = ENDW +
  TRAD, NSAV_COMM = DEMD + CGDS, ENDWS_COMM (SLUG > 0), ENDWM_COMM, ENDWC_COMM =
  (capital). 25 coefficients read from `basedata.har` (DVER, SAVE, VDGA, VDGM,
  VIGA, VIGM, VDPA, VDPM, VIPA, VIPM, EVOA, EVFA, VDFA, VIFA, VFM, VIFM, VDFM,
  VDEP, VIMS, VIWS, VXWD, VXMD, VST, VKB, VTWR, DPSM) and 11 from
  `default.prm` (SLUG, ESUBD, INCPAR, SUBPAR, ESUBT, ESUBVA, ETRAE, RORFLEX,
  RORDELTA, ESUBM; RDLT = 1 in every dataset). Every value coefficient has an
  Update; the shares (CONSHR, MSHRS, SVA, STC, ...) are Formulas, recomputed
  every step. `(initial)` coefficients: UTILPRIV, UTILGOV, UTILSAVE and the EV
  household's starting values.
- `gtap.sti` (condensation): **omitted** atall, avaall, tf, tfd, tfm, tgd, tgm,
  tpd, tpm (exogenous at 0, absent from `sl4dump.har`); **substituted and
  backsolved** 53 variables (pgov, qg, pgd, pgm, pg, qgm, qp, ppd, ppm, qpm, ao,
  ava, qva, af, qf, pfd, pfm, pf, qfm, afe, pva, qfe, pfob, pms, qtmfsd, ptrans,
  atmfsd, pcif, compvalad and 24 CNT*). Backsolved variables are in
  `sl4dump.har`, so the condensation does not change the comparison.
- `init.cmf` and every `run.cmf` (30, found with `equilibria.sources.reference(
  dataset, "gemsim", experiment=<shock>_<closure>)`): Gragg 2-4-6 (init.cmf:
  Euler 2). **std**: 37 exogenous entries, every cell of 36 variables (afall,
  afcom, afeall, afecom, afereg, afesec, afreg, afsec, ams, aoall, aoreg, aosec,
  atd, atf, atm, ats, au, avareg, avasec, cgdslack, dpgov, dppriv, dpsave,
  endwslack, incomeslack, pfactwld, pop, profitslack, psaveslack, tm, tms, to,
  tp, tradslack, tx, txs) plus `qo(ENDW_COMM,REG)`. **unemp** = std + `swap
  pfactreal("UnSkLab","EU_28") = qo("UnSkLab","EU_28")`.
- Shocks (one cell each; commodity names differ by dataset): `pfactwld = 1`;
  `tms(<food>,"EU_28",<ROW|JPN>) = -10`; `aoall(<manuf>,"USA") = 2`;
  `qo("Capital","EU_28") = 5`; `txs(<manuf|Chem>,"USA","EU_28") = 2`.
- Each result folder: `run.cmf`, `sl4dump.har` (234 headers 0001..0234, one per
  variable; long names are truncated in `coeff_name`, e.g. three headers read
  "CNTtech_af..": map by TABLO order), `updated.har` (the 25 value headers),
  `solution.sl4`, consoles. GEMSIM's own accuracy (tariff_std, 3x3): linear
  results "4 at 0 figures, 20 at 2, 232 at 3, 928 at 4, 205 at 5, 499 at 6";
  levels results mostly 6 figures. `sl4dump.har` is float32.

### The data

| | 3x3 | 10x7 | 20x41 |
|---|---|---|---|
| REG x TRAD (MARG) | 3 x 3 (Svces) | 7 x 10 (Svces) | 41 x 20 (Services) |
| ENDW (sluggish) | 5 (Land, NatRes) | same | same |
| zero VFM cells | 24 of 60 | 133 of 385 | 1517 of 4305 |
| zero VTWR cells | 11 of 27 | 88 of 490 | 7481 of 33620 |
| zero-by-zero shares | none | 7 (Energy in cgds and in Gov: VIFA = VDFA = 0, VIGA = VDGA = 0) | none |
| smallest VIMS | 2e-5 | 2e-6 | 3e-21 |
| negative base levels | none | none | SAVE < 0 in one region |
| sigma | ESUBT = 0 everywhere; ESUBVA = 1 only for cgds (an empty VA nest); ESUBD, ESUBM in [1.15, 11.5] | | |
| ETRAE | Land -1, NatRes -0.001 | Land -0.99999994 | same |
| INCPAR min | 0.38 | 1e-6 | 1e-6 |

`basedata.har` also holds GTAP 7 headers the TABLO does not read (FTRV, ADRV,
CSEP, ...). GEMSIM on 10x7 reports "ZERO DIVIDED BY ZERO operations was 7,
default value 0" for GMSHR and FMSHR although the TABLO has no Zerodivide
statement there, and gives non-zero percent changes for those zero cells.

### What equilibria has

- `CESTree` (ADR-0013): nested CES from `alpha(child, parent, owner)`, sigma = 0
  and sigma = 1 branches, node shifters, a top shifter that scales its children,
  leaves of another variable family. One owner set, 1-D.
- `CDEDemand` (`blocks/demand/cde.py`): MANAGE's CDE rows `term = alpha b u^(eb)
  p^b (y/pop)^(-b)`, `scale = sum term`, `q = y/p term/scale`, `1 = sum
  term/b`, a money-metric row at unit prices, and a share row.
- `AgentPrices`: `pa(good, agent) = (1 + rate) price(good)`.
- `ArmingtonDual` (two sources, one composite per good) and `CETDual` (two
  destinations): neither fits GTAP's index domains.
- The SIMPLE template (`templates/horridge_simple/`): cmf reader, `check`-based
  comparison, the Divisia `xgdp` post-step (Tornqvist over 32 solves).

## Approach

### Normalisation and calibration

Every market price is 1 at base (`pm` of goods, endowments and cgds, `pim`,
`pmes`, `pt`, `pcgds`) and so is every agent composite (`pf`, `pp`, `pg`, `pva`).
Base quantities are the HAR's market-price values: `qo = VOM`, `qfd = VDFM`,
`qfm = VIFM`, `qxs = VXMD`, `qtmfsd = VTWR`, `qfe = VFM`, `qf = VFA`,
`qp = VPA`, `qg = VGA`, `qva = VVA`, `kb = VKB`, `qcgds = REGINV`. Agent prices
start at their tax powers: `PFD = VDFA/VDFM`, `PFM = VIFA/VIFM`, `PFE =
EVFA/VFM`, `PS = VOA/VOM` (`EVOA/VOM` for endowments), `PFOB = VXWD/VXMD`,
`PCIF = VIWS/VXMD`, `PMS = VIMS/VXMD`. Power instruments start at
`TXS = VXMD/VXWD`, `TMS = VIMS/VIWS`, `TX = TM = TP = 1`, `TO = PS/PM`; every
technology shifter at 1. POP is normalised to 1 (only its percent change
matters). Every CES weight is a value share of the HAR, taken on the cost side so
the unit-cost rows hold exactly at prices 1; the float32 noise (3.3e-7 on 3x3)
sits in the market rows and the `check` period absorbs it.

CDE: `b = SUBPAR`, `e = INCPAR`; at base `UP = 1`, `z_i = (s_i/b_i)/sum(s/b)`,
`B_i = z_i (PRIVEXP/POP)^b_i` (the shared block's `alpha`). Regional household:
`eta = sum_i s_i e_i` (UELASPRIV), `bP = eta0 XSHRPRIV0`, `bG = XSHRGOV0`,
`bS = XSHRSAVE0`, and the utility weights `DPAR = DPARSUM (eta XP, XG, XS) /
(eta XP + XG + XS)`.

### Equation by equation

Notation: uppercase is the level, lowercase GEMPACK's percent change.
"CESTree(firm)" is one tree per owner (j, r) with nodes `out`, `va` and one
composite per traded good, and leaves the endowments and the dom/imp sources.

| TABLO equations | shape | levels form | domain | block |
|---|---|---|---|---|
| ZEROPROFITS, VADEMAND, INTDEMAND | CES (ESUBT, 0 in data) over VA and composites, output shifter ao, input shifters ava, af | `PS AO = PS0 CES(PVA/AVA, PF/AF)`; `QVA AVA = VVA (QO/AO)/QO0 (PS AO/PS0 / (PVA/AVA))^ESUBT`; same for QF with AF | (j, r) | CESTree(firm), top node `out` with shifter AO, node shifters AVA, AF |
| VAPRICE, ENDWDEMAND | CES (ESUBVA) over endowments, shifter afe | `PVA = CES(PFE/AFE / PFE0)`, `QFE AFE = VFM QVA/VVA (PVA/(PFE/AFE/PFE0))^ESUBVA` | (e, j, r) live cells | CESTree(firm), node `va` (no rows for cgds: VVA = 0) |
| ICOMPRICE, INDDOM, INDIMP | CES (ESUBD) dom/imp | `PF = CES(PFD/TFD0, PFM/TFM0)`, `QFD = VDFM QF/VFA (PF/(PFD/TFD0))^ESUBD` | (i, j, r) | CESTree(firm), composite nodes, dom/imp leaves |
| DMNDDPRICE, DMNDIPRICES, MPFACTPRICE, SPFACTPRICE | identity (tax power) | `PFD = TFD PM`, `PFM = TFM PIM`, `PFE = TF PM` (mobile), `TF PMES` (sluggish) | | `AgentPrices` (rate = power - 1, fixed; tf, tfd, tfm omitted) |
| PCOMPRICE, PHHLDDOM, PHHLDAGRIMP, TPDSHIFT, TPMSHIFT, PHHDPRICE, PHHIPRICES | CES (ESUBD); identity | `PP = CES(PPD/TPD0, PPM/TPM0)`, `PPD = TPD TP PM`, `PPM = TPM TP PIM` | (i, r) | CESTree(hh), owner r; the wedges in `TaxWedges` (product of two powers) |
| PHHLDINDEX, PRIVATEU, PRIVDMNDS, UTILELASPRIV | CDE (implicit expenditure function) | `sum_i B_i UP^(e_i b_i) (PP_i/(YP/POP))^b_i = 1`, `QP_i = s_i YP/PP_i`, `s_i = b_i z_i / sum b z`, `ETA = sum s_i e_i` | (i, r) | `CDEDemand` (owner = household = REG), reading `PP` and `QP` from CESTree(hh). `ppriv` is **not** a levels price: Divisia (below) |
| GPRICEINDEX, GOVDMNDS, GOVU, GCOMPRICE, GHHLDDOM, GHHLDAGRIMP, GHHDPRICE, GHHIPRICES | Cobb-Douglas over composites; CES dom/imp | `PGOV = prod PG^theta`, `PG QG = theta YG`, `UG = YG/(POP PGOV)` | (i, r) | CESTree(gov), top node sigma = 1 (the CD branch) |
| PRIVCONSEXP, GOVCONSEXP, SAVING, UTILITELASTIC, DPARAV, DISTPARSUM | regional household, CD upper level with a CDE lower level | `YP = Y (bP/ETA)/D`, `YG = Y bG/D`, `SAVE = Y bS/D`, `D = bP/ETA + bG + bS`; `UTILELAS = (ETA XP + XG + XS)/DPARSUM` | r | model-specific `RegionalHousehold` |
| UTILITY | CD utility | `U = AU UP^dP UG^dG US^dS`, `US = QSAVE/POP` (normalised) | r | `RegionalHousehold` |
| SAVEPRICE | **Divisia** | `d ln PSAVE_r = d ln PCGDS_r + sum_s [(NETINV_s - SAVE_s)/GLOBINV] d ln PCGDS_s` | r | `DivisiaRows` (Tornqvist increment, previous point as parameters) |
| REGIONALINCOME, FACTORINCOME, TGCRATIO ... TINCRATIO, DINDTAXRATIO, DTAXRATIO | value totals; `(change)` ratios | `INCOME = FY + INDTAX`, `FY = sum_e PM QO - VDEP`, `DEL_TAXRx = TAXx/INCOME` | r | `RegionalHousehold` (incomes), post-step for the `del_*` ratios |
| OUTPUTPRICES, FACTORINCPRICES | identity | `PS = TO PM` | (NSAV, r) | `TaxWedges` |
| MKTCLTRD_MARG, MKTCLTRD_NMRG, MKTCLDOM, MKTCLIMP | quantity sums at one price | `QO = QDS + sum_s QXS + QST`; `QDS = sum_j QFD + QPD + QGD`; `QIM = sum_j QFM + QPM + QGM` | (i, r) | model-specific `GoodsMarkets` |
| MKTCLENDWM, ENDW_PRICE, ENDW_SUPPLY, MKTCLENDWS | mobile: sum; sluggish: CET (ETRAE) | `QO = sum_j QFE`; `PM^(1-ETRAE) = sum_j REVSHR PMES^(1-ETRAE)`, `QOES = VFM QO/QO0 (PM/PMES)^ETRAE`, `QOES = QFE` | (e, r), (e, j, r) | `FactorMarkets` (model-specific) + the CET: CESTree with sigma = ETRAE < 0 (owner (e, r)) or model-specific (open question 6) |
| DPRICEIMP, IMPORTDEMAND | CES (ESUBM) over source regions, shifter ams | `PIM = CES((PMS/AMS)/PMS0)`, `QXS AMS = VXMD QIM/QIM0 (PIM/((PMS/AMS)/PMS0))^ESUBM` | (i, r, s) | CESTree(imports): owner s, parent i, leaves (i, r) |
| EXPRICES, MKTPRICES, FOBCIF | identities, Leontief margins | `PFOB = PM/(TX TXS)`, `PMS = TM TMS PCIF`, `PCIF = PFOB + sum_m tau PT/ATMFSD`, `tau = VTWR/VXMD` | (i, r, s) | model-specific `BilateralPrices` |
| QTRANS_MFSD, TRANSTECHANGE, TRANS_DEMAND, PTRANSPORT, TRANSVCES, TRANSCOSTINDEX | Leontief route demand; CD world margin supply | `QTMFSD = VTWR (QXS/VXMD)/ATMFSD`, `QTM = sum QTMFSD`, `PT = prod_r PM(m,r)^theta`, `PM QST = theta PT QTM`; `ptrans` is a report (Leontief price, default shares where VTFSD = 0) | (m, i, r, s) | `TradeMargins` (model-specific) + CESTree(margin) sigma = 1 owner m, or inside `TradeMargins` |
| AOWORLD, AVAWORLD, AFWORLD, AFEWORLD, TRANSTECHANGE | sums of percent shifters | products: `AO = AOSEC AOREG AOALL`, ... | | `Shifters` (model-specific link rows) |
| KAPSVCES, KAPRENTAL, CAPGOODS, PRCGOODS, KBEGINNING, KEND, RORCURRENT, ROREXPECTED, BALDWIN | one-element sums; identities | `KB = VKB QO_cap/QO_cap0`, `RENTAL = PS_cap`, `PCGDS = PS_cgds`, `KE = (1 - delta) KB + QCGDS`, `RORC = PS_cap QO_cap/(PCGDS KB) - delta`, `RORE = RORC ((KE/KB)/(KE0/KB0))^(-RORFLEX)` | r | model-specific `GlobalBank` |
| RORGLOBAL, GLOBALINV, PRICGDS, WALRAS_S, WALRAS_D, WALRAS | RORDELTA = 1: `rore = rorg + cgdslack`; Divisia `globalcgds`, `pcgdswld` | `RORE/RORE0 = RORG CGDSLACK` (RORG free); `walras_sup`, `walras_dem` values; `walraslack` a post-step check | r, global | `GlobalBank`; Divisia ones post-step |
| PRIMFACTPR, PRIMFACTPRWLD | **Divisia**; `pfactwld` exogenous: the numeraire | `d ln PFACTWLD = sum_{e,r} [VOM(e,r)/sum VOM] d ln PM(e,r)` | global | `DivisiaRows` (numeraire increment row) |
| REALRETURN | identity over a Divisia | `PFACTREAL = PM/PPRIV`, `d ln PPRIV = sum_i CONSHR d ln PP` | (e, r) | `DivisiaRows` for the swapped cell (unemp), post-step otherwise |
| PRICEINDEXREG, REGSUPRICE, REGDEMPRICE, TOTeq, PGDP_r, QGDP_r, COMPVALADEQ, the 18 world indices (pxw ... qowu, valuew), EXPPRICE .. TOT2eq | **Divisia** | Tornqvist over the K path points | | post-steps |
| VGDP_r, VREGEX/VREGIM (values), VWLDOUTUSE, TRADEBAL_i, TRADEBALANCE, DTBALRATIO, EVREG, EVWLD | value totals; `(change)` | exact end-point values | | post-step `NationalAccounts` |
| GOVUSHD, PRIVDMNDSEV, PRIVATEUEV, UTILELASPRIVEV, DPARAVEV, UTILITELASTICEV, PCONSEXPEV, GOVCONSEXPEV, SAVINGEV, SAVEUEV, INCOME_EQUIV | the EV household at the `check` prices | find YEV with `U(YEV, prices of check) = U(shock)` (CDE + CD upper level) | r | post-step `EquivalentVariation` (open question 7) |
| EV_DECOMPOSITION, WORLDEV, CNT_* (45) | `(linear,change)`: path integrals | trapezoid sums of `0.01 EVSCALFACT x coefficient x percent change` over the path | | post-steps |

Hard-coded constants: `100` and `0.01` (percent units) only; no economic
constant is hard-coded in an equation (unlike SIMPLE). The ID01 function is not
used; zero data meets `Zerodivide` defaults: `SVA` uses `SVADEFAULT` where
VVA = 0, `VTMUSESHR`, `VTSUPPSHR` and `VTFSD_MSH` have explicit defaults, and the
terms-of-trade shares use `Zerodivide (zero_by_zero) default 0`.

Shifter directions: every GTAP shifter enters as `p - a` (effective price
`P/A`, effective quantity `Q A`), which is `CESTree`'s convention (`p/lambda`),
so `lambda = A` directly (not the reciprocal, unlike SIMPLE's `afac`). The
output shifter `ao` enters `ps + ao` on the price side and `qo - ao` on every
input: `CESTree`'s top shifter. `tx` and `txs` are reciprocal on `pfob`
(`pfob = pm - tx - txs`: a `txs` shock of +2 is an export-tax cut). Task 5
checks every direction against a one-cell shock on 3x3.

### Divisia rows and the path

A Divisia row is a value-weighted sum over Formula coefficients: its weights move
along the shock, so its level is an integral over the equilibrium curve. With one
shocked instrument the curve is unique, so the integral is well defined (any
parametrisation of the shock gives the same number), but no end-point form
equals it. Three of them feed the solve or the closure:

| row | why it cannot be a post-step | end-point substitute | its gap (3x3) |
|---|---|---|---|
| numeraire `pfactwld` (std and unemp) | it fixes the price level of the solve | Laspeyres in endowment prices | 6.8e-3 points on every nominal variable (endow_std); real variables unaffected (homogeneity) |
| `pfactreal(UnSkLab,EU_28)` (unemp) | the swapped cell ties the wage to `ppriv` | Konus (CDE cost at base utility); Laspeyres | 1.2e-4 points on real variables (endow_unemp); Laspeyres 1.9e-4 |
| `psave` | splits SAVE into price and quantity: `qsave`, `u`, the EV household | `PSAVE = PCGDS` | 2e-2 points on `u`, 7.7e3 on EV (prod_std) |

The template walks the shock: the recipe runs K `step` periods (ADR-0011) with
the instrument at `prior (1 + pct/100)^(k/K)`. In each step the three rows are
Tornqvist increments from the previous period's levels and weights, which a
`divisia_carry` step writes into parameters of the `DivisiaRows` block before the
solve (ADR-0006: the block does not know periods). After the last step, every
post-step Divisia index is the sum of its trapezoid increments, and a Richardson
step combines a K-path and a 2K-path (`(4 X_2K - X_K)/3`). Measured: the
un-extrapolated error falls 4x per doubling of K (qiw, tariff_std: 1.34e-3,
3.35e-4, 8.5e-5, 2.25e-5 points at K = 8, 16, 32, 64); with Richardson, K = 2
already gives GEMSIM's floor in all 10 runs.

### Zero data

GTAP 6.2 has no ID01; its zero cells are dead flows. In levels:

- a CES edge with a zero value share is not an edge (CESTree's rule): `QFE`,
  `QFD`, `QFM`, `QGD`, `QGM`, `QTMFSD` are fixed at 0 and their price cells at
  their start; a node with no child (VA of cgds, Energy in cgds and Gov in 10x7)
  has no rows and is fixed;
- a sluggish `PMES` cell with VFM = 0 has no CET row and is fixed;
- GEMSIM's zero-by-zero defaults (10x7) only matter for the dead cells;
- every excluded cell is excluded from the comparison **by its base data**
  (VFM, VVA, VDFM, VIFM, VDGM, VIGM, VTWR = 0), not by a solved level, and
  counted per variable (3x3: 24 `pfe`/`qfe`, 15 `pmes`/`qoes`, 3 `pva`/`qva`,
  11 `qtmfsd` cells). GEMSIM reports non-zero percent changes for many of them.

### Variable map (summary)

Every reported variable maps to a levels variable or a post-step value; the full
table is Task 9's names map (ADR-0009 style). Percent variables compare as
`L_check (1 + x/100)`; the 15 `(change)` ones as `L_check + x` (DTBALi, DTBAL,
DTBALR, EV, WEV and the 10 `del_*` ratios); the 47 `(linear,change)` ones as
path sums. Mixed-domain variables are split by the TABLO's set: `pm(NSAV,r)` is
`PM_E`, `PM_T` and `PCGDS`; `qo(NSAV,r)` is `QO_E`, `QO_T`, `QCGDS`; `pmes`,
`qoes` are the sluggish cells; `to(NSAV,r)` is `TO_E`, `TO_T` and 1 for cgds;
`CNTalleffir(DEMD,r)` is two equations over ENDW and TRAD.

### Closures

The template reads the closure from `run.cmf`: the exogenous list (whole
variables and the `qo(ENDW_COMM,REG)` cells) and each `swap A = B` (A must be
endogenous and B exogenous before; anything else raises). It accepts exactly
two closures and rejects any other:

| | fixed | free |
|---|---|---|
| **std** | every cell of the 36 exogenous variables at its `check` level (instruments, shifters, slacks, `pfactwld`, `pop`), `QO(e,r)` for every endowment | every other levels variable |
| **unemp** | std, but `PFACTREAL(UnSkLab,EU_28)` fixed and `QO(UnSkLab,EU_28)` free | |

GEMPACK closures are square: the levels system has no Walras slack. RORG is free
and pinned by saving = investment, which Walras' law implies from the other rows;
`walraslack` is a post-step check (GEMSIM: 0 to 1e-7). Measured: the scratch
system is square and non-singular in both closures (condition 46 on 3x3), and a
second start jittered by +-25 % in logs lands on the same point (|dx| <=
2.5e-14) in all 10 runs.

### Shocks (ADR-0003)

The shock step reads `shock <var>(<cells>) = <value>;` from `run.cmf`
(case-insensitive elements, `uniform` over a set, no arguments = every cell) and
sets the instrument's level in each step period:

| TABLO shock | levels instrument | kind |
|---|---|---|
| `pfactwld = 1` | `PFACTWLD` (the numeraire's Divisia level) | percent |
| `tms(i,r,s) = -10` | `TMS(i,r,s)`, a power: `PMS = TM TMS PCIF` | percent |
| `txs(i,r,s) = 2` | `TXS(i,r,s)`, reciprocal on PFOB | percent |
| `aoall(j,r) = 2` | `AOALL(j,r)`, `AO = AOSEC AOREG AOALL` | percent |
| `qo(e,r) = 5` | `QO(e,r)` of an exogenous endowment | percent |

A shock on an endogenous cell of the chosen closure, a no-op shock, or a shock on
a post-step variable raises.

### Comparison with GEMSIM

- Recipe: `base` (calibrate), `check` (replicate, no shock), `step_1 ...
  step_K` (shock walked in K steps), then the post-steps (Divisia indices,
  welfare, national accounts) and the Richardson step over a K and a 2K path.
- Reference: `sl4dump.har` (every variable) and `updated.har` (the 25 values,
  compared as `base x growth` against our `L_shock/L_check`).
- Base: our own solved `check` period (as SIMPLE).
- Exogenous unshocked variables are compared too (they must be 0 in the
  reference).
- Metrics per run and variable: max percentage-point gap, max relative level gap,
  the excluded cell count; for values, max relative gap. Every max-of-abs
  tracker raises on NaN.
- **No tolerance here.** Task 10 measures all 30 runs; the maintainer sets it
  (set on 2026-12-03: Decisions 13 to 18).

## Feasibility check (scratchpad, not committed)

numpy + Newton (central-difference Jacobian) on the real system reduced by
substitution (49 unknowns on 3x3, 232 on 10x7, 2256 on 20x41); everything else
is explicit. Runs are K-step chained solves with Richardson.

| check | result |
|---|---|
| base residual (3x3, float32 HAR) | 3.3e-7; `check` solves it to 8e-15 |
| homogeneity (numeraire_std, numeraire_unemp) | every price +1 %, every quantity 0, to 1e-6 points |
| all 10 runs of 3x3, K = 16/32 Richardson, 198 of 232 headers | worst 1.13e-5 points (`qxs`/`qtmfsd` of the tariff's own flow, +51 %); by group: production 6.5e-6, trade 1.1e-5, household 2.0e-6, investment 6.0e-6, Divisia indices 7.5e-6, household Divisia and welfare (ppriv, p, psave, qsave, u, the EV household) 2.2e-6 points |
| value variables | EV, WEV, EV_ALT, WEV_ALT, CNTqor, CNTalleffr, CNTtotr, CNTcgdsr, CNTtech_aor within 6e-5 relative; DTBAL 1.8e-5; `del_*` within 1.4e-4 relative of values near 1e-6. In the numeraire runs GEMSIM reports CNTalleffr 2.6e-4 and CNTcgdsr 7.9e-4 (million USD) where the exact value is 0: its own noise |
| `updated.har` (7 runs) | within 5.4e-7 relative (float32: 0.25 resolution on 2.1e6) |
| same with K = 2/4 Richardson | the same worst gaps in every group (endow_std, endow_unemp, tariff_std) |
| 10x7, tariff_std and endow_unemp, K = 8/16 | worst 1.23e-5 points; 7 zero-by-zero cells excluded |
| time | 3x3: 4 to 5 s per run (K = 16 + 32); 10x7: 17 to 25 s |
| not compared | 34 detail CNT headers (pieces of CNTalleffr and CNTtech*, which match), CNTdpar (dpar never shocked) |

### Flagged variables and the evidence

No variable is above 1e-4 points with the chained forms. These were flagged on
the way, with the cross-injection that decided them:

1. **Every nominal variable, endow runs, end-point numeraire**: 6.8e-3 points.
   (a) GEMSIM's point in our rows: every structural block <= 6.1e-8, the
   Laspeyres numeraire row 6.6e-5 (endow_std), 5.5e-5 (endow_unemp).
   (c) second start: same point. The chained numeraire closes it (3e-6).
2. **Real variables, endow_unemp, end-point real wage**: 1.2e-4 points (Konus),
   1.9e-4 (Laspeyres). (a) the real-wage row at GEMSIM's point 6.8e-7, every other
   block <= 6e-8. Chained `ppriv`: 6.5e-6.
3. **World quantity indices (qiw, qxw, qiwcom, qxwreg, qgdp, compvalad)**, chain
   without Richardson: 3.35e-4 points at K = 16, falling 4x per doubling
   (quadrature error); 1.7e-6 with Richardson.
4. **u, qsave, yev, EV with PSAVE = PCGDS**: up to 2e-2 points and 7.7e3;
   chained psave: 2.2e-6 points or better.
5. **pfe, pmes, pva** on zero-data cells: up to 4.3 points; excluded by base
   data (GEMSIM's percent change of a price of nothing).

## Block map and shared-block gaps

| block | shared or model-specific | gap |
|---|---|---|
| CESTree(firm): out, va, composites, endowment and dom/imp leaves; shifters AO (top), AVA, AF, AFE | shared | owners are (j, r) and leaves (i, s) or (e): GTAP is 3-D; CESTree is 2-D. Flattened compound sets (as SIMPLE's `c.s` leaves) or a multi-set owner (open question 4) |
| CESTree(hh): composites with dom/imp leaves | shared | same |
| CESTree(gov): CD top, composites, dom/imp leaves | shared | same; sigma = 1 branch exists |
| CESTree(imports): owner s, parent i, leaves (i, r) | shared | a leaf belongs to one parent: fine; flattened (i, r) leaves |
| CESTree(margin supply): CD over regions | shared or in `TradeMargins` | owner m only |
| sluggish CET | CESTree with sigma = ETRAE < 0, or model-specific | CESTree has never run with sigma < 0; `CETDual` is two-destination (open question 6) |
| `CDEDemand` | shared | index order (owner, bundle); its money-metric row prices at 1, GTAP's EV prices at `check` and includes the upper level (open question 7); `ETA` must be built from its share row |
| `AgentPrices` for single-power wedges | shared | rate = power - 1; GTAP's wedges are powers and some are products (`TPD TP`, `TM TMS`, `1/(TX TXS)`): those in `TaxWedges` (open question 5) |
| `RegionalHousehold`, `GlobalBank`, `GoodsMarkets`, `FactorMarkets`, `BilateralPrices`, `TradeMargins`, `Shifters`, `DivisiaRows` | model-specific | no shared block has GTAP's regional household, global bank or bilateral margins; each docstring says why |
| post-steps: Divisia indices, welfare decomposition, terms-of-trade decomposition, national accounts, EV household, Richardson | model-specific steps | the SIMPLE `divisia_xgdp` step is single-variable: generalise to "trapezoid over the path of any (weight, log) pair" |

## Datasets, size and memory

| | variables (= rows) | scratch reduced | expected solve | CI |
|---|---|---|---|---|
| 3x3 | about 830 | 49 | seconds | yes |
| 10x7 | about 10 000 | 232 | under a minute per run (6 solves) | yes (measure first) |
| 20x41 | about 325 000 (firm trees 112 000, bilateral 136 000, margins 60 000) | 2256 | estimate 3 to 6 GB and 5 to 15 min per IPOPT solve; K = 2 + 4 is 6 solves per run, so 30 to 90 min per run, 5 to 15 h for 10 runs | no: local `slow`, one run at a time under the owner's caps, or the homelab |

The 20x41 numbers are estimates from the variable count; Task 11 measures the
first run with `--max-seconds` and `--max-rss-gb` before running the rest.
`gtap6_3x4`, `gtap6_5x5` and `gtap6_15x10` have data but no GEMSIM runs: smoke
tests only, unless the owner records references.

## Alternatives considered

- **End-point Divisia substitutes** (Laspeyres or Fisher numeraire, Konus
  `ppriv`, `PSAVE = PCGDS`): one solve per run, but measured gaps of 6.8e-3,
  1.2e-4 and 2e-2 points. Rejected unless the maintainer excludes those
  variables (open question 1).
- **A different numeraire** (fix one price): exact for real variables in std
  (the model is homogeneous), but every nominal variable then needs the Divisia
  rescaling, which needs the path anyway; and unemp still needs `ppriv`.
- **Model-specific GTAP blocks for the nests** (no CESTree): simpler to read
  against the TABLO, but AGENTS.md asks for reuse first; kept as option C of
  open question 4.
- **Solve in percent changes like GEMSIM**: not a levels template.
- **The reduced Newton system as the template's solver**: fast (2256 unknowns
  on 20x41) but not blocks on Pyomo; kept only as the scratch evidence.

## Verification

- Unit: HAR reader (sets, 25 + 11 headers, zero cells counted), cmf reader on
  all 30 `run.cmf` (closure and shock typed by hand in the test), calibration
  (every levels row at base below the float32 noise; check in 0 iterations),
  each block's rows at base, square in both closures on 3 datasets, a one-cell
  shock per shifter in the right direction.
- Homogeneity: numeraire_std and numeraire_unemp move every price by 1 % and no
  quantity.
- Parity: 30 runs against `sl4dump.har` and `updated.har`, at the tolerance the
  maintainer sets after Task 10.

## Task plan

Each task is one PR-sized step with its own test, in order.

1. **HAR reader** (`templates/gtap6/data.py`): sets (with the TABLO's derived
   sets and orders: NSAV = ENDW + TRAD + CGDS), the 36 headers as float64, the
   zero-cell masks. Test: literal values and shapes on 3x3 and 10x7.
2. **cmf reader**: exogenous list with cell arguments, `swap`, `shock` with
   `uniform`, set names and case-insensitive elements; reject unknown closures.
   Test: the 30 `run.cmf`, expected cells typed by hand (std, unemp).
3. **Calibration** (`calibration.py`): the normalisation and parameter tables
   above. Test: every row of the scratch levels system at base below 1e-6 on 3x3
   (float32), check solve in 0 iterations after re-basing.
4. **Shared-block work** per open questions 4, 6, 7: compound sets (or the
   CESTree multi-set owner), the sigma < 0 test, the CDE money metric. Test: the
   other templates' suites unchanged (MANAGE about 5 min).
5. **Model-specific blocks** (`blocks.py`): RegionalHousehold, GlobalBank,
   GoodsMarkets, FactorMarkets, BilateralPrices, TradeMargins, TaxWedges,
   Shifters. Test: rows at base; one-cell shocks move the right way.
6. **Template and closures** (`template.py`): the trees, the blocks in order,
   dead cells fixed, `closure` from the cmf. Test: square in std and unemp on 3
   datasets; homogeneity (numeraire runs) in one end-point solve.
7. **DivisiaRows, the path recipe and the shock step** (`recipe.py`,
   `steps.py`): K step periods, `divisia_carry`, the shock kinds, Richardson.
   Test: the numeraire row's increment equals the trapezoid of the weights; a
   shock moves only step periods; K = 2/4 on 3x3 endow_unemp within 1e-5 points
   of K = 16/32.
8. **Post-steps**: Divisia report indices, national accounts, the EV household,
   the welfare and terms-of-trade decompositions. Test: EV = EV_ALT (identity)
   and walraslack = 0 at the end of a run.
9. **Comparison harness and names map** (`parity.py`): every header, mixed
   domains split, excluded cells counted, NaN raises. Test: the reference fed as
   our shock period gives 0; one moved cell is the worst.
10. **Measurement** (no tolerance): all runs of 3x3 and 10x7, then 20x41 one run
    at a time under caps, written to `measurement.md` at a clean SHA. The
    maintainer sets the tolerance.
11. **20x41**: time and memory of one run first; the maintainer decides the rest.
12. **Parity tests, CI, docs**: parametrised over the runs (20x41 `slow`), CI
    groups and durations, codecov component, `docs/site/guide/templates.md`,
    `docs/glossary.md` (CDE, global bank, Divisia numeraire, `(linear,change)`),
    the door or a `PENDING` entry (ADR-0012), then handoff to `port-to-jax`.

## Open questions for the maintainer

1. **The three Divisia rows inside the solve** (numeraire, unemp real wage,
   psave).
   (a) K-step chained solve with Richardson (K = 2 and 4 suffice on 3x3; 6
   solves per run); (b) end-point substitutes and exclude or loosen the affected
   variables (measured 6.8e-3, 1.2e-4, 2e-2 points); (c) chain only where needed
   (unemp and the welfare block), end-point numeraire plus a scale fix.
   **Recommendation: (a)**, with K a recipe field (default 4, Richardson
   against 2); it is the only option that reaches GEMSIM's floor in every
   variable, and the recipe's `step` kind already exists.
2. **Divisia report indices and decompositions** (52 headers: ppriv, p, pgdp,
   qgdp, tot, the 18 world indices, the ToT decomposition, EV_ALT and 45 CNT*).
   (a) all as post-steps over the same path; (b) only the headline ones (ppriv,
   p, psave, qsave, u, EV, pgdp, qgdp, tot, EV_ALT) and the rest out of parity;
   (c) none. **Recommendation: (a)**: the path exists for question 1, each
   index is a few lines, and the scratch matched all it computed.
3. **Tolerance**: none proposed. Measured floor: 1.13e-5 points (7.5e-8 relative
   in level) on percent variables, 5.4e-7 on `updated.har` values, 6e-5
   relative on value changes. **Recommendation**: set it after Task 10 over 30
   runs, with the step emulator (skill step 8) run on any cell above the
   floor.
4. **GTAP's 3-D index domains in 2-D shared blocks** (CESTree owners (j, r),
   leaves (i, s); imports (i, r, s)).
   (A) flattened compound sets in the template, as SIMPLE's `c.s` leaves, with
   the names map splitting them back; (B) extend CESTree (and AgentPrices) to a
   tuple of owner sets, a shared change proven on SIMPLE, simple_open and
   MANAGE; (C) model-specific GTAP nests. **Recommendation: (A)** now (no shared
   change, SIMPLE precedent), and (B) as a follow-up if the 20x41 build with
   flattened sets is slow.
5. **Tax wedges**: (a) `AgentPrices` with rate = power - 1 for single powers
   (tfd, tfm, tgd, tgm, tf, to) and a model-specific `TaxWedges` for the
   products (`TPD TP`, `TM TMS`, `1/(TX TXS)`); (b) everything in `TaxWedges`;
   (c) `AgentPrices` plus link rows `RATE = TM TMS - 1`. **Recommendation:
   (a)**: reuse where the form fits, GEMPACK's powers kept as the instruments
   so every shock is a plain percent.
6. **Sluggish endowments (CET over sectors)**: (a) CESTree with sigma = ETRAE
   (< 0), after a test that its rows equal the CET; (b) model-specific
   `SluggishEndowments`; (c) extend `CETDual` to n destinations.
   **Recommendation: (a)** if the test passes (the CES algebra holds for
   sigma < 0), else (b).
7. **The EV household**: (a) a model-specific `EquivalentVariation` post-step at
   the `check` prices, as GEMSIM (CDE + CD upper level, solved for YEV); (b)
   `CDEDemand`'s money-metric row (unit prices, private demand only), adjusted.
   **Recommendation: (a)**: (b) prices at 1 not at `check` and leaves out the
   government and saving shares.
8. **Zero-by-zero cells (10x7)**: fixed at 0, excluded by base data and
   counted (recommended), or reproduce GEMSIM's default-0 shares to compare
   their percent changes too.
9. **The 34 detail CNT headers**: (a) compute them (same terms as CNTalleffr)
   (recommended, cheap); (b) leave them out and list them.
10. **20x41**: local `slow` only, one run at a time under time and memory caps,
    or on the homelab. **Recommendation**: measure one run (Task 11) on the
    homelab first; never two large runs in parallel on the Mac.
11. **cmf reader**: (a) generalise SIMPLE's into a shared GEMPACK module (touches
    area `templates/horridge_simple`); (b) a GTAP 6 copy. **Recommendation:
    (a)**: GTAP needs exogenous lists with cell arguments, which every future
    GEMPACK port will need too.
12. **Datasets without references** (`gtap6_3x4`, `gtap6_5x5`, `gtap6_15x10`):
    smoke tests (build, square, homogeneity) only (recommended), or record GEMSIM
    runs for them (needs the owner's OK to run GEMPACK).

## Decisions (maintainer, 2026-12-02)

The twelve open questions were answered with the recommendations above, and
two points were added.

1. **Divisia rows inside the solve** (numeraire `pfactwld`, `ppriv` under the
   unemp real wage, `psave`): (a), the shock walked in K = 4 step periods, each
   Divisia row a Tornqvist increment from the previous period, with Richardson
   against K = 2. This is the default, and the one held to parity with GEMSIM.
   **Also measured**: an end-point variant (a template flag, not the default)
   that solves the shock in one solve with each of those rows replaced by a
   Fisher index (the geometric mean of the Laspeyres and Paasche forms between
   `check` and the shock). Its gap to GEMSIM is reported per run; it is not
   held to the parity tolerance.
2. **Divisia report indices and decompositions**: (a), all as post-steps over
   the same path.
3. **Tolerance**: none chosen here. Task 10 measures every run (3x3 and 10x7
   first), then stops; the maintainer sets it. Set on 2026-12-03, below
   ("Decisions, 2026-12-03").
4. **3-D index domains**: (A), flattened compound sets in the template, no
   shared change; (B) is a follow-up if the 20x41 build is slow.
5. **Tax wedges**: (a), `AgentPrices` where its index domain fits, a
   model-specific `TaxWedges` for the rest.
6. **Sluggish endowments**: (a), `CESTree` with sigma = ETRAE < 0 if a test
   shows its rows are the CET's, else (b), a model-specific block.
7. **The EV household**: (a), a model-specific post-step at the `check` prices.
8. **Zero-by-zero cells (10x7)**: fixed at 0, excluded by base data and
   counted.
9. **The 34 detail CNT headers**: (a), computed.
10. **20x41**: never solved on the Mac. Before any 20x41 solve the port stops
    and reports the measured size (rows, nonzeros) and the memory estimated
    from the 10x7 measurement; the maintainer arranges the homelab.
11. **cmf reader**: (a), a shared GEMPACK module.
12. **Datasets without references**: smoke tests only.

## Decisions (maintainer, 2026-12-03): the tolerance, for future reviews

Set after the 30-run measurement at 11388ce2 (`measurement.md`, "Tolerance"),
written next to the numbers in `src/equilibria/templates/gtap6/parity.py` and
held by `tests/templates/gtap6/test_gtap6_parity.py`.

13. **Percent and Divisia variables**: every compared cell within **1e-4
    percentage points** of `sl4dump.har`, the same bound as SIMPLE (measured
    worst 1.67e-5 on 3x3 and 10x7, 7.3e-6 on 20x41 outside exception 1).
14. **updated.har values**: every cell within **1e-5 relative**, above the
    float32 noise of the HAR (measured worst 3.5e-6, 10x7, outside exception 2).
15. **(change) and (linear,change) variables**: compared and reported, no bound
    yet. Their relative measure is meaningless where the level is about 0
    (`del_taxrgc` on 20x41: TGC 1e-21 to 1e-26, relative gaps 1 to 4 that are
    0/0).
16. **Richardson stays the default**: one K = 4 pass leaves percents and values
    unchanged on 10x7 but the Divisia reports 6.7e-3 points off (tariff).
17. **Exception 1, proven**: gtap6_20x41 tariff_std and tariff_unemp,
    `qxw(MeatProd,CHN)`, 3.0e-3 points against the recorded run, and
    `vxwfob(MeatProd,CHN)` with it. Cause: GEMSIM's own accuracy (Gragg
    2-4-6) on an index whose components nearly cancel. Evidence: ours is
    step-stable (Richardson K = 2/4 and K = 4/8 give the same gap, 2.9985e-3,
    run at 230f8792); GEMSIM rerun on Windows (GEMPACK 11.3.004, main
    6d2e40aa), tariff_unemp, gives qxw 0.006071 at steps 8-16-24 and 0.006072
    at 20-40-60 against the reference's 0.003073, ours 0.006072, and vxwfob
    0.000972 at both against the reference's -0.001684; GEMSIM's reference
    point in our rows satisfies the MeatProd/CHN rows to 1.3e-5 (worst row
    anywhere 2.4e-4, ppriv SouthAsia), and a second start reconverges to the
    same point. Encoded cell by cell, not as a looser global bound
    (`parity.CELL_EXCEPTIONS`): tariff_unemp's two cells are held at 1e-4 to
    GEMSIM's 20-40-60 values; tariff_std, with no finer GEMSIM run recorded,
    to 3.0e-3 points against the recorded run until one is.
    **Superseded the same day**: the 20x41 parity tests then showed about 30
    such cells per tariff run (up to 2.2e-3 points, all tiny changes in CHN),
    not one. GEMSIM was rerun at 20-40-60 for both tariff runs and recorded
    (`gemsim_tariff_{unemp,std}_steps20-40-60`): the 27 tariff_unemp cells are
    within 3.9e-7 of it, and tariff_std's qxw is 0.003254 there and in ours
    (0.000264 at 2-4-6). The two runs now compare against 20-40-60
    (`cmf.REFERENCE_STEPS`, the evidence next to it) at the normal bound;
    `parity.CELL_EXCEPTIONS` is empty.
19. **gtap6_20x41 leaves the Pyomo parity test** (ADR-0014: a Pyomo run stops
    at 3 minutes; a 20x41 run takes about 14). It was measured once on Pyomo
    (the 30-run table) and is tested on JAX, the family backend.
18. **Exception 2, proven**: gtap6_20x41 VIWS updated values (worst
    (Fishing,AUS,EU_28) -9.43e-5 relative; 61 cells past 1e-5). Cause:
    basedata.har breaks VIWS = VXWD + sum_m VTWR (-9.41e-5 at that cell, 61
    cells past 1e-5; none in 3x3 or 10x7, worst 3e-6). Our model enforces the
    identity; GEMSIM carries VIWS as given (its numeraire run scales VIWS
    uniformly, worst deviation 4.5e-7). Every VIWS cell is compared against
    GEMSIM's updated VXWD + sum_m VTWR; the 61 cells where that matters are
    counted (`parity.value_identity_cells`, `RunGaps.identity_cells`). A
    cut-off at 1e-5 on the data gap was tried first and failed: in
    (FoodProd,EGY,EU_28) the data are off by 9.9e-6, under the cut, and ours
    missed GEMSIM's VIWS by 1.05e-5 in all 8 non-tariff 20x41 runs (f6a87c28). A data test (`test_gtap6_data.py::test_viws_identity_in_the_data`)
    reads basedata.har only and fails if the imbalance changes, so a data fix
    removes the exception loudly.
