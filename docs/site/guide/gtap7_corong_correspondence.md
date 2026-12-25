# GTAP 7: Corong, TABLO, GAMS and equilibria

<!-- GENERATED FROM src/equilibria/compare/maps/gtap7_corong.yaml: do not edit by hand.
     Regenerate: uv run python scripts/gtap/gen_corong_doc.py -->

One row per equation of the GTAP v7.0 TABLO file (`gtapv7.tab` as shipped with RunGTAP
3.75), linked to the equation number in Corong et al. (2017), the GAMS equation of van
der Mensbrugghe (2018) and the equilibria equation family. Each row was read in both
definitions, the TABLO equation and the equilibria block, and the pairing is by
content, not by variable name. Where an equilibria equation differs on purpose, the
row says why.

Sources:

- Corong, E. L., Hertel, T. W., McDougall, R., Tsigas, M. E. and van der Mensbrugghe, D.
  (2017). The Standard GTAP Model, Version 7. *Journal of Global Economic Analysis*
  2(1): 1-119. DOI 10.21642/JGEA.020101AF.
- van der Mensbrugghe, D. (2018). The Standard GTAP Model in GAMS, Version 7.
  *Journal of Global Economic Analysis* 3(1): 1-83, Appendix A, Table A.1.

The table lives in `src/equilibria/compare/maps/gtap7_corong.yaml`;
`tests/compare/test_gtap7_corong.py` checks that it has one row per TABLO equation and
that every GAMS/equilibria pair is a pair of the tested name map (`gtap7_names.yaml`).

| Status | Meaning | Rows |
|---|---|---|
| `levels` | same content, written in levels | 78 |
| `index` | a Divisia index of the `.tab` written in levels as a Fisher, Törnqvist or unit-value index; equal to second order | 6 |
| `inline` | substituted into another equation | 14 |
| `instrument` | sums exogenous shifters; equilibria exposes the instrument | 8 |
| `post_solve` | computed after the solve | 11 |
| `deviation` | different on purpose, or a branch is missing | 2 |
| `absent` | reporting or closure variable equilibria does not compute | 94 |

**Unit elasticities.** CES nests with sigma = 1 (ESUBG = 1 is usual in the data): unit_sigma='gempack' (gtap_default(), unemp() and gtap7_gempack) writes the exact Cobb-Douglas dual, as the .tab does; unit_sigma='gams' (the field default) solves them at 1.01, as the cal.gms of 2018 (#192). With tariffs up 10 % on the GTAP 10A bases, 1.01 moves the % changes by up to 0.12 points against GEMPACK, and the exact form by up to 0.0034.

## Corrections to the published concordances

Table A.1 of van der Mensbrugghe (2018) pairs GAMS and TABLO equations by the name of the variable they determine. Where the content of the TABLO equation is another GAMS equation, the table follows the content:

| TABLO | Table A.1 | By content | Why |
|---|---|---|---|
| `E_qds` | `xseq` | `pdeq` | E_qds is the sum of the agents' domestic demands (Corong eq. 58), GAMS PDEQ; XSEQ splits supply between the domestic market and exports (E_pds). |
| `E_qinv` | `xieq` | `savfeq` | E_qinv is the rule that allocates investment across regions (Corong eqs. 80 and 83), GAMS SAVFEQ; XIEQ is the value of investment, pi*xi = yi. |
| `E_rorg` | `rorgeq` | `pwfacteq` | In the .tab E_rorg defines the world factor price index pfactwld (Corong et al. 2017, footnote 57), GAMS PWFACTEQ; rorg comes from E_globalcgds. |

Two slips in the prose of Corong et al. (2017) are resolved by the paper's own listings: `E_pe1` is equation 68 and `E_pe2` equation 71 (the text swaps them), and `E_qinv` implements equations 80 and 83 (the text says 78 and 83).

## Deviations and index numbers

| TABLO | Corong | equilibria | Status | Why |
|---|---|---|---|---|
| `E_ppriv` | 31 | `eq_pcons` | deviation | Different index: pcons = sum of current budget shares times prices (the GAMS form); GEMPACK's ppriv is a Divisia index along the path. Measured in TBL65A: pcons +9.59 %, ppriv +9.258 %. Where GEMPACK uses ppriv as a deflator, equilibria uses the household Tornqvist index ppriv_tornqvist (overwrite.py), +9.2574 %. |
| `E_qinv` | 80, 83 | `eq_savf` | deviation | Only the RORDELTA = 1 branch exists: capFlex, risk*rore = rorg with risk calibrated at the base, so rore moves as rorg (Corong eq. 80). The RORDELTA = 0 branch (fixed shares of global net investment, eq. 83) is GAMS capShrFix, which the blocks do not implement (docs/site/guide/gtap_closures.md). capFix (real foreign saving fixed) is a GAMS closure with no .tab counterpart. |
| `E_psave` | 85 | `eq_psave`, `eq_chisave` | index | The .tab integrates a value-weighted (Divisia) index along the solution path; equilibria writes it in levels as psave = chiSave*pi with chiSave a Tornqvist index against the base. Equal to second order; psave - pinv over GEMPACK's: 1.00 in TBL62A, TBL45A and TBL65A. The GAMS 2018 code differs (chiSave squared, fixed base weights: 2.03-2.52 times smaller); reported to van der Mensbrugghe, who adopted the fix (07-12-2026). |
| `E_pcgdswld` |  | `eq_pigbl` | index | The .tab integrates a value-weighted (Divisia) index along the solution path; equilibria writes a unit value (pigbl*xigbl = sum of net investment value), which equals it to first order only. Gap not measured. |
| `E_pfactor` | 97 | `eq_pfact` | index | The .tab integrates a value-weighted (Divisia) index along the solution path; equilibria writes it in levels as a Fisher index. Equal to second order; gap not measured. |
| `E_rorg` | 97 | `eq_pwfact` | index | The .tab integrates a value-weighted (Divisia) index along the solution path; equilibria writes it in levels as a Fisher index. Equal to second order; as the numeraire it rescales every nominal price by one common factor (1.0002 in TBL65B); real results do not change. |
| `E_pgdp` |  | `eq_pgdpmp` | index | pgdpmp = gdpmp/rgdpmp, the implicit Fisher deflator. The .tab integrates a value-weighted (Divisia) index along the solution path; equilibria writes it in levels as that deflator. Equal to second order; gap not measured. |
| `E_qgdp` |  | `eq_rgdpmp` | index | The .tab integrates a value-weighted (Divisia) index along the solution path; equilibria writes it in levels as a Fisher quantity index between base and shock. Equal to second order; gap not measured. |

## Full table


### Production

| Corong | TABLO | GAMS | equilibria | Status | Why |
|---|---|---|---|---|---|
| 1 | `E_qint` | `ndeq` | `eq_nd` | levels |  |
| 2 | `E_qva` | `vaeq` | `eq_va` | levels |  |
| 3 | `E_qo` | `pxeq` | `eq_pxeq` | levels | Zero profit in percentage changes; equilibria writes its CES dual price (Corong eq. 3 with eqs. 1-2 substituted), the GAMS form. |
| 4 | `E_qfa` | `xapeq` | `eq_xaa_activity` | levels |  |
| 5 | `E_pint` | `pndeq` | `eq_pndeq` | levels |  |
| 6 | `E_qfe` | `xfeq` | `eq_xfeq` | levels |  |
| 7 | `E_pva` | `pvaeq` | `eq_pvaeq` | levels |  |
| 8 | `E_qfd` | `xdeq` | `eq_xda` | levels | TABLO writes one equation per agent; equilibria one family with the agent as an index. |
| 9 | `E_qfm` | `xmeq` | `eq_xma` | levels | TABLO writes one equation per agent; equilibria one family with the agent as an index. |
| 10 | `E_pfa` | `paeq` | `eq_paa` | levels | TABLO writes one equation per agent; equilibria one family with the agent as an index. |
|  | `E_ao` |  |  | instrument | TABLO adds the components of an exogenous shifter (all + by sector/region/commodity). equilibria, like GAMS, exposes only the fully indexed component as an instrument (aoall -> axp); a by-sector or by-region shock is the same value set cell by cell. |
|  | `E_afa` |  |  | instrument | TABLO adds the components of an exogenous shifter (all + by sector/region/commodity). equilibria, like GAMS, exposes only the fully indexed component as an instrument (afall -> lambdaio); a by-sector or by-region shock is the same value set cell by cell. |
|  | `E_ava` |  |  | instrument | TABLO adds the components of an exogenous shifter (all + by sector/region/commodity). equilibria, like GAMS, exposes only the fully indexed component as an instrument (avaall -> lambdava); a by-sector or by-region shock is the same value set cell by cell. |
|  | `E_afe` |  |  | instrument | TABLO adds the components of an exogenous shifter (all + by sector/region/commodity). equilibria, like GAMS, exposes only the fully indexed component as an instrument (afeall -> lambdaf); a by-sector or by-region shock is the same value set cell by cell. |
|  | `E_aint` |  |  | instrument | TABLO adds the components of an exogenous shifter (all + by sector/region/commodity). equilibria, like GAMS, exposes only the fully indexed component as an instrument (aintall -> lambdand); a by-sector or by-region shock is the same value set cell by cell. |
| 11 | `E_qca` | `xeq` | `eq_x` | levels |  |
| 12 | `E_po` | `xpeq` | `eq_po` | levels |  |
| 13 | `E_ps` | `ppeq` | `eq_pp_rai` | levels |  |
| 14 | `E_pb` |  |  | absent | Reporting index of the basic price of output; neither GAMS nor equilibria defines it and no model equation uses it. It follows from the solution (pp_rai, x). |
| 15 | `E_pca` | `peq` | `eq_peq` | levels | ESUBQ in the .tab is 1/sigma; equilibria reads sigmas = 1/ESUBQ, with ESUBQ=0 as perfect substitutes (gtap_parameters.py). |
| 16 | `E_qc` | `pseq` | `eq_xs` | levels |  |

### Regional income and household

| Corong | TABLO | GAMS | equilibria | Status | Why |
|---|---|---|---|---|---|
| 17 | `E_fincome` | `factyeq` | `eq_facty` | levels |  |
| 18 | `E_y` | `regyeq` | `eq_regy` | levels |  |
| 19 | `E_qsave` | `rsaveq` | `eq_rsav` | levels | The distribution parameters are Params in equilibria (betap, betag, betas); dppriv and dpgov cannot be shocked. betas becomes a Variable under the capFixDp closure, the analogue of dpsave endogenous. |
| 20 | `E_yg` | `ygeq` | `eq_yg` | levels | The distribution parameters are Params in equilibria (betap, betag, betas); dppriv and dpgov cannot be shocked. betas becomes a Variable under the capFixDp closure, the analogue of dpsave endogenous. |
| 21 | `E_yp` | `yceq` | `eq_yc` | levels | The distribution parameters are Params in equilibria (betap, betag, betas); dppriv and dpgov cannot be shocked. betas becomes a Variable under the capFixDp closure, the analogue of dpsave endogenous. |
| 22 | `E_uelas` | `phieq` | `eq_phi` | levels |  |
| 23 | `E_dpav` |  |  | inline | Enters only E_uelas; equilibria writes phi from betap/betag/betas directly. The distribution parameters are Params in equilibria (betap, betag, betas); dppriv and dpgov cannot be shocked. betas becomes a Variable under the capFixDp closure, the analogue of dpsave endogenous. |
| 24 | `E_p` |  |  | inline | Price of the household's disposition of income, used only by E_u; equilibria writes top utility from uh, ug and us (Cobb-Douglas) and needs no composite price. |
| 25 | `E_u` | `ueq` | `eq_u` | levels |  |
|  | `E_dpsum` |  |  | absent | Only needed to hold the sum of the distribution parameters fixed (dpsum exogenous); equilibria has no such closure. The distribution parameters are Params in equilibria (betap, betag, betas); dppriv and dpgov cannot be shocked. betas becomes a Variable under the capFixDp closure, the analogue of dpsave endogenous. |

### Private consumption

| Corong | TABLO | GAMS | equilibria | Status | Why |
|---|---|---|---|---|---|
| 26 | `E_qpa` | `xaceq` | `eq_xc` | levels | TABLO writes CDE demand with the elasticities EP and EY (Corong eqs. 27-29, coefficients); equilibria writes it in levels as pa*xc = xcshr*yc with the shares from eq_zcons/eq_xcshr (GAMS ZCONSEQ/XCSHREQ, no TABLO counterpart). |
| 30 | `E_uepriv` | `phipeq` | `eq_phip` | levels |  |
| 31 | `E_ppriv` | `pconseq` | `eq_pcons` | deviation | Different index: pcons = sum of current budget shares times prices (the GAMS form); GEMPACK's ppriv is a Divisia index along the path. Measured in TBL65A: pcons +9.59 %, ppriv +9.258 %. Where GEMPACK uses ppriv as a deflator, equilibria uses the household Tornqvist index ppriv_tornqvist (overwrite.py), +9.2574 %. |
| 32 | `E_up` | `uheq` | `eq_uh` | levels |  |
| 33 | `E_qpd` | `xdeq` | `eq_xda` | levels |  |
| 34 | `E_qpm` | `xmeq` | `eq_xma` | levels |  |
| 35 | `E_ppa` | `paeq` | `eq_paa` | levels |  |

### Government consumption

| Corong | TABLO | GAMS | equilibria | Status | Why |
|---|---|---|---|---|---|
| 36 | `E_qga` | `xageq` | `eq_xg` | levels | CES nests with sigma = 1 (ESUBG = 1 is usual in the data): unit_sigma='gempack' (gtap_default(), unemp() and gtap7_gempack) writes the exact Cobb-Douglas dual, as the .tab does; unit_sigma='gams' (the field default) solves them at 1.01, as the cal.gms of 2018 (#192). With tariffs up 10 % on the GTAP 10A bases, 1.01 moves the % changes by up to 0.12 points against GEMPACK, and the exact form by up to 0.0034. |
| 37 | `E_pgov` | `pgeq` | `eq_pg` | levels | CES nests with sigma = 1 (ESUBG = 1 is usual in the data): unit_sigma='gempack' (gtap_default(), unemp() and gtap7_gempack) writes the exact Cobb-Douglas dual, as the .tab does; unit_sigma='gams' (the field default) solves them at 1.01, as the cal.gms of 2018 (#192). With tariffs up 10 % on the GTAP 10A bases, 1.01 moves the % changes by up to 0.12 points against GEMPACK, and the exact form by up to 0.0034. |
| 38 | `E_ug` | `ugeq` | `eq_ug` | levels |  |
| 39 | `E_qgd` | `xdeq` | `eq_xda` | levels |  |
| 40 | `E_qgm` | `xmeq` | `eq_xma` | levels |  |
| 41 | `E_pga` | `paeq` | `eq_paa` | levels |  |

### Investment demand

| Corong | TABLO | GAMS | equilibria | Status | Why |
|---|---|---|---|---|---|
| 42 | `E_qia` | `xaieq` | `eq_xi` | levels | Leontief in the .tab (no ESUBI in v7.0). equilibria writes a CES with esubi read from header ESBI; absent, esubi = 0 and the nest is Leontief, as in the .tab. |
| 43 | `E_pinv` | `pieq` | `eq_pi` | levels |  |
| 44 | `E_qid` | `xdeq` | `eq_xda` | levels |  |
| 45 | `E_qim` | `xmeq` | `eq_xma` | levels |  |
| 46 | `E_pia` | `paeq` | `eq_paa` | levels |  |

### International trade and margins

| Corong | TABLO | GAMS | equilibria | Status | Why |
|---|---|---|---|---|---|
| 47 | `E_qms` | `xmteq` | `eq_xmt_agg` | levels |  |
| 48 | `E_qxs` | `xweq` | `eq_xweq` | levels |  |
| 49 | `E_pms` | `pmteq` | `eq_pmteq` | levels |  |
| 50 | `E_qtmfsd` | `xmgmeq` | `eq_xmgm` | levels |  |
| 51 | `E_ptrans` | `pwmgeq` | `eq_pwmg` | levels |  |
| 52 | `E_qtm` | `xtmgeq` | `eq_xtmg` | levels |  |
| 53 | `E_qst` | `xatmgeq` | `eq_xaa_tmg` | levels | CES nests with sigma = 1 (ESUBS = 1 is usual in the data): unit_sigma='gempack' (gtap_default(), unemp() and gtap7_gempack) writes the exact Cobb-Douglas dual, as the .tab does; unit_sigma='gams' (the field default) solves them at 1.01, as the cal.gms of 2018 (#192). With tariffs up 10 % on the GTAP 10A bases, 1.01 moves the % changes by up to 0.12 points against GEMPACK, and the exact form by up to 0.0034. |
| 54 | `E_pt` | `ptmgeq` | `eq_ptmg` | levels |  |
|  | `E_atmfsd` |  |  | instrument | TABLO adds the components of an exogenous shifter (all + by sector/region/commodity). equilibria, like GAMS, exposes only the fully indexed component as an instrument (atm/atf/ats/atd -> lambdamg); a by-sector or by-region shock is the same value set cell by cell. |
| 55 | `E_pfob` | `pefobeq` | `eq_pefobeq` | levels | The uniform tx(c,s) of the .tab is not a separate instrument: etax/mtax are 0 and chipm is 1 in every dataset, and a tx(c,s) shock is applied as a power shock to the bilateral exptx (shocks.py, mode 'power': (1+t)(1+p)-1), which reproduces the product of the two powers. |
| 56 | `E_pcif` | `pmcifeq` | `eq_pmcifeq` | levels |  |
| 57 | `E_pmds` | `pmeq` | `eq_pmeq` | levels | The uniform tm(c,d) of the .tab is not a separate instrument: etax/mtax are 0 and chipm is 1 in every dataset, and a tm(c,d) shock is applied as a power shock to the bilateral imptx (shocks.py, mode 'power': (1+t)(1+p)-1), which reproduces the product of the two powers. |
|  | `E_pr` |  |  | absent | Target ratio for a variable import levy (pds - pms); used only by closures that endogenize tm to hold it. equilibria has no variable-levy closure. |

### Domestic markets and agent prices

| Corong | TABLO | GAMS | equilibria | Status | Why |
|---|---|---|---|---|---|
| 58 | `E_qds` | `pdeq` | `eq_pdeq` | levels |  |
| 59 | `E_pds` | `xseq`, `peteq` | `eq_xseq`, `eq_peteq` | levels | Corong eq. 59 split in two: xs = xds + xet and xet = sum of bilateral exports. The supply of margin services (qst) enters through the domestic demand of the tmg agent in eq_pdeq. With omegax = omegaw = inf (standard GTAP) eq_xds, eq_xet and eq_peeq reduce to pd = pet = pe = ps, the single pds of the .tab. |
| 60 | `E_pfd` | `pdpeq` |  | inline | pdp = pd*(1+dintx) and pmp = pmt*(1+mintx): equilibria writes them inline (as the GAMS macros M_PDP/M_PMP do with ifSUB=1) in both formulations. |
| 61 | `E_pfm` | `pmpeq` |  | inline | pdp = pd*(1+dintx) and pmp = pmt*(1+mintx): equilibria writes them inline (as the GAMS macros M_PDP/M_PMP do with ifSUB=1) in both formulations. |
| 62 | `E_ppd` | `pdpeq` |  | inline | pdp = pd*(1+dintx) and pmp = pmt*(1+mintx): equilibria writes them inline (as the GAMS macros M_PDP/M_PMP do with ifSUB=1) in both formulations. |
| 63 | `E_ppm` | `pmpeq` |  | inline | pdp = pd*(1+dintx) and pmp = pmt*(1+mintx): equilibria writes them inline (as the GAMS macros M_PDP/M_PMP do with ifSUB=1) in both formulations. |
| 64 | `E_pgd` | `pdpeq` |  | inline | pdp = pd*(1+dintx) and pmp = pmt*(1+mintx): equilibria writes them inline (as the GAMS macros M_PDP/M_PMP do with ifSUB=1) in both formulations. |
| 65 | `E_pgm` | `pmpeq` |  | inline | pdp = pd*(1+dintx) and pmp = pmt*(1+mintx): equilibria writes them inline (as the GAMS macros M_PDP/M_PMP do with ifSUB=1) in both formulations. |
| 66 | `E_pid` | `pdpeq` |  | inline | pdp = pd*(1+dintx) and pmp = pmt*(1+mintx): equilibria writes them inline (as the GAMS macros M_PDP/M_PMP do with ifSUB=1) in both formulations. |
| 67 | `E_pim` | `pmpeq` |  | inline | pdp = pd*(1+dintx) and pmp = pmt*(1+mintx): equilibria writes them inline (as the GAMS macros M_PDP/M_PMP do with ifSUB=1) in both formulations. |
|  | `E_tpd` |  |  | instrument | tpd = tpdall + tpreg; equilibria exposes the agent-level domestic tax target dintx_tgt (tpdall/tfd -> dintx). A uniform tpreg shock is set cell by cell. |
|  | `E_tpm` |  |  | instrument | tpm = tpmall + tpreg; equilibria exposes mintx_tgt (tpmall/tfm -> mintx). A uniform tpreg shock is set cell by cell. |

### Factor markets

| Corong | TABLO | GAMS | equilibria | Status | Why |
|---|---|---|---|---|---|
| 68 | `E_pe1` | `pfteq` | `eq_pfteq`, `eq_xft` | levels | vdM (2018) Table A.1 pairs E_qes1 with PFEQ and E_pe1 with PFTEQ; by content the mobile branch of eq_pfeq (omegaf = inf: pfy = pft) is E_qes1 and the mobile branch of eq_pfteq (xft = sum xf) is E_pe1. |
| 69 | `E_qes1` | `pfeq` | `eq_pfeq` | levels | vdM (2018) Table A.1 pairs E_qes1 with PFEQ and E_pe1 with PFTEQ; by content the mobile branch of eq_pfeq (omegaf = inf: pfy = pft) is E_qes1 and the mobile branch of eq_pfteq (xft = sum xf) is E_pe1. |
| 70 | `E_qes2` | `pfeq` | `eq_pfeq` | levels | Sluggish branch of eq_pfeq: CET allocation with omegaf = -ETRAE. Mobility comes from the EFLG header of the .prm (gtapv7.tab:192-215), not from ETRAE; the GAMS 2018 code reads it from sets.har instead (the mobility error reported to van der Mensbrugghe, 07-12-2026). When omegaf is not given, equilibria reads ETRE by factor, averaged over regions (gtap_parameters.py), while the .tab has ETRAE(e,r): exact only when ETRE is the same in every region, as in all 59 parameter files under data/ (checked 08-12-2026). |
| 71 | `E_pe2` | `pfteq` | `eq_pfteq` | levels | Sluggish branch of eq_pfteq: the CET price aggregate of pfy. |
|  | `E_qes3` | `pfeq` | `eq_pfeq` | levels | Fixed (sector-specific) branch of eq_pfeq: xf = xscale*gf*(pfy/pabs)^etaff, fixed when etaff = 0 (the .tab's qes = qesf with qesf exogenous). |
| 74 | `E_pfe` | `pfaeq` | `eq_pfaeq` | levels |  |
| 75 | `E_pes` | `pfyeq` | `eq_pfyeq` | levels |  |
| 72, 73 | `E_peb` |  |  | inline | qfe = qes: equilibria has one variable xf for demand and supply of each factor in each activity. |

### Investment allocation and capital

| Corong | TABLO | GAMS | equilibria | Status | Why |
|---|---|---|---|---|---|
| 76 | `E_ke` | `kapendeq` | `eq_kapEnd` | levels |  |
| 77 | `E_rental` | `arenteq` | `eq_arent` | levels | Capital is found by name (capital/cap/k/kap) rather than by the ENDWC set. |
| 78 | `E_rorc` | `rorceq` | `eq_rorc` | levels |  |
|  | `E_kb` | `kstockeq` | `eq_kstock` | levels | krat*kstock = sum of capital endowment; same name-based capital lookup as E_rental. |
| 79 | `E_rore` | `roreeq` | `eq_rore` | levels |  |
| 80, 83 | `E_qinv` | `savfeq` | `eq_savf` | deviation | Only the RORDELTA = 1 branch exists: capFlex, risk*rore = rorg with risk calibrated at the base, so rore moves as rorg (Corong eq. 80). The RORDELTA = 0 branch (fixed shares of global net investment, eq. 83) is GAMS capShrFix, which the blocks do not implement (docs/site/guide/gtap_closures.md). capFix (real foreign saving fixed) is a GAMS closure with no .tab counterpart. |
|  | `E_expand` |  |  | absent | Reporting: growth of investment relative to the capital endowment; no model equation uses it and it follows from xiagg and xft. |
| 82, 84 | `E_globalcgds` | `xigbleq`, `rorgeq` | `eq_xigbl`, `eq_rorg` | levels | One TABLO equation switched by RORDELTA. eq_xigbl always defines global net investment (Corong eq. 82); eq_rorg defines rorg as the net-investment-weighted mean of rore (eq. 84) except under capFlex, where eq_savf ties rorg to each rore. |
| 85 | `E_psave` | `psaveeq`, `chiSaveeq` | `eq_psave`, `eq_chisave` | index | The .tab integrates a value-weighted (Divisia) index along the solution path; equilibria writes it in levels as psave = chiSave*pi with chiSave a Tornqvist index against the base. Equal to second order; psave - pinv over GEMPACK's: 1.00 in TBL62A, TBL45A and TBL65A. The GAMS 2018 code differs (chiSave squared, fixed base weights: 2.03-2.52 times smaller); reported to van der Mensbrugghe, who adopted the fix (07-12-2026). |
|  | `E_pcgdswld` | `pigbleq` | `eq_pigbl` | index | The .tab integrates a value-weighted (Divisia) index along the solution path; equilibria writes a unit value (pigbl*xigbl = sum of net investment value), which equals it to first order only. Gap not measured. |

### Tax revenue

| Corong | TABLO | GAMS | equilibria | Status | Why |
|---|---|---|---|---|---|
| 86 | `E_del_taxrout` | `ytaxeq` | `eq_ytax` | levels | ytax[r,'pt']. The .tab tracks each revenue as an ordinary change in its ratio to INCOME; equilibria carries the revenue in levels (ratio = ytax/regy). |
| 87 | `E_del_taxrfu` | `ytaxeq` | `eq_ytax` | levels | ytax[r,'ft'] + ytax[r,'fs']: GAMS splits the factor-use tax (fcttx) from the factor subsidy (fctts); the .tab has one tfe. The .tab tracks each revenue as an ordinary change in its ratio to INCOME; equilibria carries the revenue in levels (ratio = ytax/regy). |
| 88 | `E_del_taxriu` | `ytaxeq` | `eq_ytax` | levels | ytax[r,'fc']. The .tab tracks each revenue as an ordinary change in its ratio to INCOME; equilibria carries the revenue in levels (ratio = ytax/regy). |
| 89 | `E_del_taxrpc` | `ytaxeq` | `eq_ytax` | levels | ytax[r,'pc']. The .tab tracks each revenue as an ordinary change in its ratio to INCOME; equilibria carries the revenue in levels (ratio = ytax/regy). |
| 90 | `E_del_taxrgc` | `ytaxeq` | `eq_ytax` | levels | ytax[r,'gc']. The .tab tracks each revenue as an ordinary change in its ratio to INCOME; equilibria carries the revenue in levels (ratio = ytax/regy). |
| 91 | `E_del_taxric` | `ytaxeq` | `eq_ytax` | levels | ytax[r,'ic']. The .tab tracks each revenue as an ordinary change in its ratio to INCOME; equilibria carries the revenue in levels (ratio = ytax/regy). |
| 93 | `E_del_taxrexp` | `ytaxeq` | `eq_ytax` | levels | ytax[r,'et']. The .tab tracks each revenue as an ordinary change in its ratio to INCOME; equilibria carries the revenue in levels (ratio = ytax/regy). |
| 92 | `E_del_taxrimp` | `ytaxeq` | `eq_ytax` | levels | ytax[r,'mt']. The .tab tracks each revenue as an ordinary change in its ratio to INCOME; equilibria carries the revenue in levels (ratio = ytax/regy). |
| 94 | `E_del_taxrinc` | `ytaxeq` | `eq_ytax` | levels | ytax[r,'dt']. The .tab tracks each revenue as an ordinary change in its ratio to INCOME; equilibria carries the revenue in levels (ratio = ytax/regy). |
| 95 | `E_del_indtaxr` | `ytaxindeq` | `eq_ytax_ind` | levels | The .tab tracks each revenue as an ordinary change in its ratio to INCOME; equilibria carries the revenue in levels (ratio = ytax/regy). |
| 96 | `E_del_ttaxr` | `ytaxtoteq` | `eq_ytax_tot` | levels | The .tab tracks each revenue as an ordinary change in its ratio to INCOME; equilibria carries the revenue in levels (ratio = ytax/regy). |

### Numéraire and Walras' law

| Corong | TABLO | GAMS | equilibria | Status | Why |
|---|---|---|---|---|---|
| 97 | `E_pfactor` | `pfacteq` | `eq_pfact` | index | The .tab integrates a value-weighted (Divisia) index along the solution path; equilibria writes it in levels as a Fisher index. Equal to second order; gap not measured. |
| 97 | `E_rorg` | `pwfacteq` | `eq_pwfact` | index | The .tab integrates a value-weighted (Divisia) index along the solution path; equilibria writes it in levels as a Fisher index. Equal to second order; as the numeraire it rescales every nominal price by one common factor (1.0002 in TBL65B); real results do not change. |
|  | `E_walras_sup` |  |  | inline | Terms of E_walraslack; equilibria writes the check as one row (eq_walras). |
|  | `E_walras_dem` |  |  | inline | Terms of E_walraslack; equilibria writes the check as one row (eq_walras). |
|  | `E_walraslack` | `walraseq` | `eq_walras` | levels | Both check the omitted market (global saving = global investment): equilibria drops eq_yi of the residual region and walras holds its residual. |

### Reporting

| Corong | TABLO | GAMS | equilibria | Status | Why |
|---|---|---|---|---|---|
|  | `E_pfactreal` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (pf, pfy over the household price index). |
|  | `E_pebfactreal` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (pf, pfy over the household price index). |
|  | `E_pefactreal` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (pf, pfy over the household price index). |
|  | `E_psw` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (terms of trade from pefob and pmcif). |
|  | `E_pdw` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (terms of trade from pefob and pmcif). |
|  | `E_tot` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (terms of trade from pefob and pmcif). |
|  | `E_vgdp` | `gdpmpeq` | `eq_gdpmp` | levels |  |
|  | `E_pgdp` | `pgdpmpeq` | `eq_pgdpmp` | index | pgdpmp = gdpmp/rgdpmp, the implicit Fisher deflator. The .tab integrates a value-weighted (Divisia) index along the solution path; equilibria writes it in levels as that deflator. Equal to second order; gap not measured. |
|  | `E_qgdp` | `rgdpmpeq` | `eq_rgdpmp` | index | The .tab integrates a value-weighted (Divisia) index along the solution path; equilibria writes it in levels as a Fisher quantity index between base and shock. Equal to second order; gap not measured. |
|  | `E_compvalad` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (pf, xf). |
|  | `E_vxwfob` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob). |
|  | `E_vxwreg` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob). |
|  | `E_vxwcom` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob). |
|  | `E_vxwwld` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob). |
|  | `E_vmwcif` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pmcif). |
|  | `E_vmwreg` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pmcif). |
|  | `E_vmwcom` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pmcif). |
|  | `E_valuew` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (x, p_rai, pa). |
|  | `E_valuewu` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (x, p_rai, pa). |
|  | `E_pxw` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob). |
|  | `E_pxwreg` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob). |
|  | `E_pxwcom` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob). |
|  | `E_pxwwld` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob). |
|  | `E_pmw` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pmcif). |
|  | `E_pmwreg` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pmcif). |
|  | `E_pmwcom` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pmcif). |
|  | `E_pw` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (x, p_rai, pa). |
|  | `E_pwu` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (x, p_rai, pa). |
|  | `E_qxw` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob). |
|  | `E_qxwreg` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob). |
|  | `E_qxwcom` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob). |
|  | `E_qxwwld` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob). |
|  | `E_qmw` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pmcif). |
|  | `E_qmwreg` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pmcif). |
|  | `E_qmwcom` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pmcif). |
|  | `E_qow` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (x, p_rai, pa). |
|  | `E_qowu` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (x, p_rai, pa). |
|  | `E_del_tbalc` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob, pmcif, regy). |
|  | `E_del_tbal` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob, pmcif, regy). |
|  | `E_ywld` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob, pmcif, regy). |
|  | `E_del_tbalry` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (xw, pefob, pmcif, regy). |
|  | `E_pm_cr` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (terms of trade from pefob and pmcif). |
|  | `E_c1_cr` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (terms of trade from pefob and pmcif). |
|  | `E_c2_cr` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (terms of trade from pefob and pmcif). |
|  | `E_c3_cr` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (terms of trade from pefob and pmcif). |
|  | `E_c1_r` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (terms of trade from pefob and pmcif). |
|  | `E_c2_r` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (terms of trade from pefob and pmcif). |
|  | `E_c3_r` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (terms of trade from pefob and pmcif). |
|  | `E_tot2` |  |  | absent | Reporting aggregate: no model equation uses it, and equilibria does not compute it; it follows from the solution (terms of trade from pefob and pmcif). |

### Equivalent variation

| Corong | TABLO | GAMS | equilibria | Status | Why |
|---|---|---|---|---|---|
|  | `E_ugev` |  | `welfare_regional.regional_ev` | post_solve | welfare_regional.regional_ev solves the model's own household rows of the period with prices at the reference period and utility at the period: the levels form of the .tab's EV system (section 11). Row used: eq_ug. |
|  | `E_qpev` |  | `welfare_regional.regional_ev` | post_solve | welfare_regional.regional_ev solves the model's own household rows of the period with prices at the reference period and utility at the period: the levels form of the .tab's EV system (section 11). Row used: eq_xc with eq_zcons/eq_xcshr. |
|  | `E_upev` |  | `welfare_regional.regional_ev` | post_solve | welfare_regional.regional_ev solves the model's own household rows of the period with prices at the reference period and utility at the period: the levels form of the .tab's EV system (section 11). Row used: eq_uh. |
|  | `E_ueprivev` |  | `welfare_regional.regional_ev` | post_solve | welfare_regional.regional_ev solves the model's own household rows of the period with prices at the reference period and utility at the period: the levels form of the .tab's EV system (section 11). Row used: eq_phip. |
|  | `E_dpavev` |  |  | inline | Enters only E_uelasev. The distribution parameters are Params in equilibria (betap, betag, betas); dppriv and dpgov cannot be shocked. betas becomes a Variable under the capFixDp closure, the analogue of dpsave endogenous. |
|  | `E_uelasev` |  | `welfare_regional.regional_ev` | post_solve | welfare_regional.regional_ev solves the model's own household rows of the period with prices at the reference period and utility at the period: the levels form of the .tab's EV system (section 11). Row used: eq_phi. |
|  | `E_ypev` |  | `welfare_regional.regional_ev` | post_solve | welfare_regional.regional_ev solves the model's own household rows of the period with prices at the reference period and utility at the period: the levels form of the .tab's EV system (section 11). Row used: eq_yc. |
|  | `E_ygev` |  | `welfare_regional.regional_ev` | post_solve | welfare_regional.regional_ev solves the model's own household rows of the period with prices at the reference period and utility at the period: the levels form of the .tab's EV system (section 11). Row used: eq_yg. |
|  | `E_ysaveev` |  | `welfare_regional.regional_ev` | post_solve | welfare_regional.regional_ev solves the model's own household rows of the period with prices at the reference period and utility at the period: the levels form of the .tab's EV system (section 11). Row used: eq_rsav. |
|  | `E_qsaveev` |  | `welfare_regional.regional_ev` | post_solve | welfare_regional.regional_ev solves the model's own household rows of the period with prices at the reference period and utility at the period: the levels form of the .tab's EV system (section 11). Row used: eq_us. |
|  | `E_yev` |  | `welfare_regional.regional_ev` | post_solve | welfare_regional.regional_ev solves the model's own household rows of the period with prices at the reference period and utility at the period: the levels form of the .tab's EV system (section 11). Row used: eq_u with regy free. |
|  | `E_EV` |  | `welfare_regional.regional_ev` | post_solve | welfare_regional.regional_ev solves the model's own household rows of the period with prices at the reference period and utility at the period: the levels form of the .tab's EV system (section 11). Row used: EV = equivalent income - regy at the reference period. |
|  | `E_WEV` |  |  | absent | World EV: the sum of regional_ev over regions; not computed. |

### Welfare decomposition

| Corong | TABLO | GAMS | equilibria | Status | Why |
|---|---|---|---|---|---|
| 98 | `E_EV_ALT` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_WEV_ALT` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTdpar` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTpop` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqor` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqo` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqca` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqe` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqea` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqfer` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqfeer` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqfe` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqfr` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqfm` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqfd` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqpm` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqpd` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqpr` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqia` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqim` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqid` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqgr` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqgm` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqgd` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqxsr` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqxs` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqmsr` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTqms` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTalleffr` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTalleffcr` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTtotr` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTpinv` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTendwr` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTendw` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTtechr` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTtech_ao` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTtech_afe` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTtech_ava` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTtech_aint` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTtech_af` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTtech_atmfsd` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTtech_ams` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
|  | `E_CNTkb` |  |  | absent | The GTAP welfare decomposition (E_EV_ALT and its contributions) is not in equilibria. templates/gtap/welfare_decomp.py is a Huff-style approximation (11 allocative buckets, terms of trade, investment-saving, endowment; technical change not implemented; 1-3 % residual), not validated against E_EV_ALT. |
