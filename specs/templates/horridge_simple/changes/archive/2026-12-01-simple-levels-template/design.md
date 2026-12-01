# Horridge and Pearson's SIMPLE as a levels blocks template design

## Summary for the maintainer

**What.** Port SIMPLE (`data/horridge_simple/simple.tab`, GEMPACK TABLO,
linearized) to an equilibria blocks template on Pyomo, in levels, that matches the
recorded GEMSIM runs cell by cell: 4 shocks (prod, pfimp, fqexp, ftot) x 2
closures (fixcap, mobcap) x 3 datasets (`horridge_simple` 5 sectors,
`horridge_simple_d050`, `horridge_simple_d100`), plus the three older runs
(fixcap, mobcap, tariff10).

**How big.** 20 TABLO equations. 8 of them are one instance of the shared
`CESTree` (ADR-0013) over every local user, glued to the source prices by the
shared `AgentPrices` with a zero rate. The other 12 are model-specific (6 small
blocks). The shared `CESTree` needs one addition: a Cobb-Douglas branch for
sigma = 1.

**Feasibility, measured.** A throwaway numpy/scipy levels model built from the
levels forms in this design (not template code) solves all 10 small-dataset runs
and matches GEMSIM's `sl4dump.har` to **4.1e-6 percentage points or better** in
every variable but `xgdp`, and `updated.har` to 2.3e-5 absolute on values of
about 100. That is GEMSIM's own accuracy (its console: 6 figures; float32
output). `xgdp` differed by 0.069 percentage points; the cause is that the
scratch row for it (a Laspeyres sum) is not the levels counterpart of `E_xgdp`.
`E_xgdp` defines a chain (Divisia) index weighted by current factor values; its
level is the integral of that index over the single-shock equilibrium curve. A
Tornqvist quadrature over K levels solves converges to GEMSIM (K = 32:
1.6297181 against 1.6297177). Details in "Feasibility check" and
"The xgdp gap: evidence".

**Decisions for the maintainer** are at the end (open questions). The tolerance is
not proposed here: it is set after Task 8 measures all 27 runs.

## Context

### The reference

- `simple.tab`: sets COM = IND (read from header SEC), FIN = (Hou, Gov, Inv,
  Exp), LOCFIN = (Hou, Gov, Inv), USR = IND + FIN, LOCUSR = IND + LOCFIN,
  SRC = (dom, imp), FAC = (Capital, Labor), SEC = COM intersect IND. Data:
  `USE(c,s,u)`, `FACTOR(f,i)`, `SIGMA(c)`. 25 variables, 20 equations, all
  linearized: every variable is a percentage change except `delB` (`(change)`).
- `simdata.har`: 5 sectors (agr, min, mnf, rsd, srv); SIGMA = [2, 1, 2, 0, 1].
  rsd has no labor (FACTOR(Labor,rsd) = 0), no imports anywhere, and SIGMA 0.
  `USE(c,"imp","Exp")` is 0 for every c (exports are domestic goods).
- `hugeD050.har`, `hugeD100.har` (sizetest): 50 and 100 sectors, float32, SIGMA in
  {0, 1, 2} (20 and 40 goods with SIGMA = 1), 10 and 20 sectors with no labor, no
  imports and no exports. Balanced to 7e-8 relative (max |COSTS - SALES| = 1.7e-4);
  the sizetest `simple.tab` relaxes the assertion to 0.09, which these files do not
  need. They also hold headers SIMPLE does not read (K, MOD, DIFF).
- Each result folder (`data/<dataset>/gemsim_<experiment>/`, found with
  `equilibria.sources.reference(dataset, "gemsim", experiment=...)`) holds:
  - `run.cmf`: the closure (exogenous list + `swap` lines) and the `shock` lines;
    it is the source of truth for the experiment.
  - `sl4dump.har`: one header per variable (0001..0025, `coeff_name` = the
    variable), the cumulative result of **every** variable, including the partly
    exogenous `xfac`, `ffac`, `xfac_i`, `ffac_i` under fixcap. This is the
    reference for the comparison. (`read_sl4_changes` on `solution.sl4` cannot
    place those four, and `read_sl4_levels` finds no levels: the TABLO has no
    levels variables.)
  - `updated.har`: post-shock USE, FACT (values p*x), SIG.
  - `gemsim_console.txt`: Gragg 4-6-8 with extrapolation. Small dataset: "215
    results accurate to 6 figures, 1 to 5". d100: some runs have 4 to 213 results
    judged accurate to only 3 figures.

### What equilibria has

- `CESTree` (`blocks/production/ces_tree.py`, ADR-0013): a nested CES read from a
  share table `alpha(child, parent, owner)`, owner-specific `sigma(parent, owner)`,
  sigma = 0 as Leontief, per-node shifters, and leaves that are another block's
  variable priced by another block's price. No sigma = 1 branch (the dual price
  divides by `1 - sigma`).
- `AgentPrices` (`blocks/trade/agent_prices.py`): `pa(good, agent) = (1 + rate)
  * price(good)` over the cells of a 0/1 table.
- `ArmingtonDual` is one national composite per good; SIMPLE's composites are per
  (good, user), so it does not fit. The stdcge blocks of `simple_open`
  (`LeontiefComposite`, `GoodsMarket`, `FactorMarket`, ...) hard-code their set
  and variable names (I, J, F, Q, PQ, XI), so they cannot be reused here.
- The GTAP port read GEMPACK results through levels `.har` files (LEVB/LEVA) and
  `compare/maps/*.yaml`; SIMPLE has no levels in its SL4, so its reference levels
  are rebuilt from the percent changes (below).

## Approach

### Price normalisation and units

Every base price is 1 (`P`, `PA`, composite and node prices, factor prices,
`PHI`, `PFIMP`), so every base quantity equals its base value in the HAR. This is
the usual choice for a GEMPACK-derived levels model and the only one the
reference supports: GEMSIM reports only percent changes, so any base price
normalisation gives the same percent changes, and prices of 1 make the
calibration a set of value shares. Shift and policy variables are 1 at base
(`LAM`, `FFAC`, `FFAC_I`, `FQEXP`). `FTOT(l)` is the level ratio W(l)/GDP (its
base is `COSTS(l)/VGDP`), as the TABLO names it ("wtot/GDP").

### Calibration (from the HAR, per dataset)

With `USE_S(c,u) = sum_s USE(c,s,u)`, `VALADD(i) = sum_f FACTOR(f,i)`,
`COSTS(i) = sum_c USE_S(c,i) + VALADD(i)`, `COSTS(l) = sum_c USE_S(c,l)`,
`VGDP = sum_i VALADD(i)`:

| parameter | value | meaning |
|---|---|---|
| `alpha(c.s, c, u)` (leaf share) | `USE(c,s,u)/USE_S(c,u)` | source share in the composite of user u |
| `alpha(c, out, i)` | `USE_S(c,i)/COSTS(i)` | Leontief input-output coefficient |
| `alpha(va, out, i)` | `VALADD(i)/COSTS(i)` | value-added coefficient |
| `alpha(f, va, i)` | `FACTOR(f,i)/VALADD(i)` | factor share in value added |
| `alpha(c, out, l)` | `USE_S(c,l)/COSTS(l)` | Cobb-Douglas budget share |
| `sigma(c, u)` | `SIGMA(c)` | dom/imp elasticity, every user |
| `sigma(out, i)` = 0, `sigma(out, l)` = 1, `sigma(va, i)` = 0.5 | constants | 0.5 is hard-coded in E_xfac; a template field `sigma_va = 0.5` |
| `eta_exp` = 5.0 | constant | hard-coded in E_xexp; template field |
| `XEXP0(c)` | `USE(c,"dom","Exp")` | export demand scale |
| `FTOT0(l)` | `COSTS(l)/VGDP` | |

Shares are taken from the cost side so every unit-cost row holds exactly at
prices 1; on the float32 big datasets the market rows then carry the data's
1e-4 noise, which the `check` period absorbs (see "Comparison").

### Equation by equation

Notation: uppercase = level, lowercase = GEMPACK percent change of that level.
`XT(node,u)`, `PT(node,u)` and `LAM(node,u)` are the tree's quantity, price and
shifter; `X(c.s,u)` the source demands (tree leaves); `PA(c.s,u)` the price user u
pays; `P(c.s)` the source price. Nodes: `out` (an owner's top), `va`, the factors,
and one composite per commodity.

| # | TABLO equation (linearized) | levels equation | block | parameters (calibration) |
|---|---|---|---|---|
| 1 | E_pcomp: `ID01[USE_S]*pcomp(c,u) = sum_s USE(c,s,u)*p(c,s)` | `PT(c,u) = (sum_s alpha(c.s,c,u)*PA(c.s,u)^(1-sigma))^(1/(1-sigma))`; sigma = 1: `prod_s PA^alpha`; sigma = 0: `sum_s alpha*PA`. A composite with `USE_S = 0` has no row and is fixed at 1 (the ID01 guard). | `CESTree` dual-price row (sigma = 1 needs the new branch) | leaf shares, `SIGMA` |
| 2 | E_x: `x(c,s,l) = xcomp(c,l) - SIGMA(c)*[p(c,s) - pcomp(c,l)]` | `X(c.s,u) = alpha(c.s,c,u)*XT(c,u)*(PT(c,u)/PA(c.s,u))^sigma` | `CESTree` leaf demand row | leaf shares |
| 3 | E_pA: `ID01[COSTS(i)]*p(i,"dom") = sum_c USE_S(c,i)*pcomp(c,i) + VALADD(i)*pfac_f(i)` | `PT(out,i) = sum_c alpha(c,out,i)*PT(c,i) + alpha(va,out,i)*PT(va,i)` (Leontief dual) and the link `P(i.dom) = PT(out,i)` | `CESTree` dual-price row (sigma 0) + model-specific `SourcePrices` row `e_pdom` (the SEC map from industry to its commodity) | io and va coefficients |
| 4 | E_pfac_f: `ID01[VALADD]*pfac_f(i) = sum_f FACTOR(f,i)*[pfac(f,i)+afac(f,i)]` | `PT(va,i) = (sum_f alpha(f,va,i)*(PT(f,i)/LAM(f,i))^(1-0.5))^(1/(1-0.5))`, with `LAM(f,i)*AFAC(f,i) = 1` (link row, model-specific `FactorMarkets` `e_lam`) | `CESTree` dual-price row with shifter | factor shares, `sigma_va` |
| 5 | E_xfac: `xfac = z + afac - 0.5*[pfac + afac - pfac_f]` | `XT(f,i) = alpha(f,va,i)*XT(va,i)*LAM(f,i)^(0.5-1)*(PT(va,i)/PT(f,i))^0.5`; with `XT(va,i) = alpha(va,out,i)*Z(i)` this is `AFAC*Z*share*(PT(va)/(PF*AFAC))^0.5`. `FACTOR = 0` cells (Labor in rsd) have no row and stay at 0. | `CESTree` demand rows (va under out, f under va) | factor shares |
| 6 | E_xcompA: `xcomp(c,i) = z(i)` | `XT(c,i) = alpha(c,out,i)*XT(out,i)` (Leontief demand) | `CESTree` demand row (sigma 0) | io coefficients |
| 7 | E_xcompB: `xcomp(c,l) + pcomp(c,l) = wtot(l)` | `XT(c,l) = alpha(c,out,l)*XT(out,l)*PT(out,l)/PT(c,l)` (Cobb-Douglas demand; with row 10, `PT(c,l)*XT(c,l) = alpha*WTOT(l)`) | `CESTree` demand row (sigma 1) | budget shares |
| 8 | E_wtot: `wtot(l) = ftot(l) + wgdpinc` | `WTOT(l) = FTOT(l)*GDPINC` | model-specific `Absorption` | `FTOT0` |
| 9 | E_ptot: `ID01[COSTS(l)]*ptot(l) = sum_c USE_S(c,l)*pcomp(c,l)` | `PT(out,l) = prod_c PT(c,l)^alpha(c,out,l)` (the exact Cobb-Douglas price index: value shares are constant under CD, so the linear form integrates to the geometric mean) | `CESTree` dual-price row (sigma 1, new branch) | budget shares |
| 10 | E_xtot: `xtot(l) + ptot(l) = wtot(l)` | `PT(out,l)*XT(out,l) = WTOT(l)` | model-specific `Absorption` | - |
| 11 | E_xexp: `xexp(c) = fqexp(c) - 5.0*[p(c,"dom") - phi]` | `XEXP(c) = XEXP0(c)*FQEXP(c)*(P(c.dom)/PHI)^(-eta_exp)` (a quantity shift of a constant-elasticity foreign demand curve) | model-specific `ExportDemand` (no shared export-demand-curve block) | `XEXP0`, `eta_exp` = 5 |
| 12 | E_ffac_i: `sum_i FACTOR(f,i)*[xfac_i(f) - xfac(f,i)] = 0` | `XFAC_I(f) = sum_i XT(f,i)` | model-specific `FactorMarkets` | - |
| 13 | E_xdem: `ID01[SALES(c,s)]*xdem(c,s) = sum_l USE(c,s,l)*x(c,s,l) + USE(c,s,"exp")*xexp(c)` | `XDEM(c.s) = sum_u X(c.s,u) + [s = dom]*XEXP(c)` | model-specific `GoodsMarkets` | - |
| 14 | E_z: `z(i) = xdem(i,"dom")` | `XT(out,i) = XDEM(i.dom)` | model-specific `GoodsMarkets` | SEC map |
| 15 | E_pB: `p(i,"imp") = pfimp(i) + phi` | `P(c.imp) = PFIMP(c)*PHI` | model-specific `SourcePrices` (`e_pimp`) | - |
| 16 | E_pfac: `pfac(f,i) = ptot("hou") + ffac(f,i) + ffac_i(f)` | `PT(f,i) = PT(out,Hou)*FFAC(f,i)*FFAC_I(f)` (wages indexed to the household CPI) | model-specific `FactorMarkets` | - |
| 17 | E_wgdpinc: `VGDP*wgdpinc = sum FACTOR*(pfac + xfac)` | `GDPINC = sum_f,i PT(f,i)*XT(f,i)` | model-specific `NationalAccounts` | - |
| 18 | E_xgdp: `VGDP*xgdp = sum FACTOR*(xfac - afac)` (VGDP a Formula recomputed every step, FACTOR updated by `pfac*xfac`) | `d ln XGDP = sum_f,i [PT(f,i)*XT(f,i)/GDPINC] * d ln(XT(f,i)*LAM(f,i))`: a Divisia (chain) index of effective factor inputs with current value weights. Its level is the integral over the equilibrium curve of the shock; no algebraic row of the end point equals it (Laspeyres, Paasche, Fisher on factors, value added or expenditure all miss, by 2e-4 to 7e-2 points). See open question 1. | post-solve step (Tornqvist quadrature over K levels solves), not a row | - |
| 19 | E_wgdpexp: `VGDP*wgdpexp = sum_c [sum_l USE_S(c,l)*wtot(l) + USE(c,dom,exp)*(p+xexp) - SALES(c,imp)*(p+xdem)]` | `GDPEXP = sum_l WTOT(l) + sum_c P(c.dom)*XEXP(c) - sum_c P(c.imp)*XDEM(c.imp)` | model-specific `NationalAccounts` | - |
| 20 | E_delB: `100*VGDP*delB = sum E*(p+xexp-wgdpinc) - sum M*(p+xdem-wgdpinc)` | `BTOGDP = (sum_c P(c.dom)*XEXP(c) - sum_c P(c.imp)*XDEM(c.imp))/GDPINC`; `delB = BTOGDP(shock) - BTOGDP(check)` | model-specific `NationalAccounts` | - |
| - | (glue, no TABLO equation) | `PA(c.s,u) = (1 + RATE(c.s,u))*P(c.s)`, `RATE` fixed at 0 | shared `AgentPrices` | 0/1 cells where `USE > 0` |

Count: 8 equations (1-7, 9) map to the shared `CESTree` (row 3 also needs a link
row); 12 (8, 10-20) are model-specific, in 6 blocks; row 18 is a post-solve step.
`AgentPrices` adds the identity that lets every user's CES read the one source
price. The scratch solve used exactly these levels forms (with `PA = P` written
in), 230 rows x 230 unknowns on the 5-sector data.

Why model-specific for each: rows 11 (no shared constant-elasticity export demand
curve), 12-14 and 16 (the shared market and factor blocks are stdcge's, with
hard-coded names and a Walras slack SIMPLE does not need), 15 and 3's link (SEC
map, no tariff), 8, 10, 17, 19, 20 (SIMPLE's macro closure: absorption is a fixed
share of income GDP, no government budget or saving).

**Ambiguities checked numerically.** Rows 1 and 9 could be read as Laspeyres or
geometric indices; the CES/CD duals (with updated shares, as GEMSIM updates USE)
are the exact integrals and matched to 1e-6. Row 12 (`xfac_i`, "value-weighted")
is a Divisia index; the plain quantity sum is exact because every industry pays
the same price for a factor (row 16 with `ffac(f,i)` never shocked), and matched
with gap 0. It would not be exact in a run that shocks `ffac(f,i)` (open
question 6). Row 20: `delB` is the ordinary change of `(E - M)/GDP`, matched to
1e-9. Row 18 has no static form (Laspeyres 1.699, Paasche 1.563, Fisher 1.631
against 1.629718 in prod_fixcap).

### Zero data (the ID01 guards)

`ID01[V]*v = ...` sets the percent change to 0 when the data V is 0. In levels:

- a tree parent with no child (a composite with `USE_S(c,u) = 0`) gets no rows;
  its `PT` stays 1 and its `XT` 0 (fixed);
- a tree edge or leaf with zero share is not an edge (CESTree's rule): `X`, `PA`
  and factor `XT` cells with zero data are fixed at 0 and 1;
- `XDEM(c.imp)` of a good with no imports is the empty sum, 0;
- nodes that do not exist for an owner (va and factors for final users) are fixed.

A template step fixes every declared cell that has no row, as MANAGE's template
does for its trees, and a test checks the system is square in each closure.
GEMSIM still reports a percent change for some zero-level cells (for example
`xcomp(c,i) = z(i)` where `USE_S(c,i) = 0`, or `x(c,s,l)` where `USE = 0`); those
cells are excluded from the comparison and counted.

### Variable map

| TABLO | levels | base level | units | kind |
|---|---|---|---|---|
| `delB` | `BTOGDP` | `(sum E0 - sum M0)/VGDP` | ratio | `(change)`: compared as `BTOGDP(shock) - BTOGDP(check)` |
| `xgdp` | `XGDP` (post-step) | `VGDP` | base-price value | % |
| `wgdpinc` | `GDPINC` | `VGDP` | value | % |
| `wgdpexp` | `GDPEXP` | `VGDP` | value | % |
| `phi` | `PHI` | 1 | local$/foreign$ | %, numeraire, fixed |
| `xexp(c)` | `XEXP(c)` | `USE(c,dom,Exp)` | base-price value | % |
| `fqexp(c)` | `FQEXP(c)` | 1 | index | %, instrument |
| `z(i)` | `XT(out,i)` | `COSTS(i)` | base-price value | % |
| `pfimp(c)` | `PFIMP(c)` | 1 | foreign$ | %, instrument |
| `wtot(l)` | `WTOT(l)` | `COSTS(l)` | value | % |
| `ftot(l)` | `FTOT(l)` | `COSTS(l)/VGDP` | ratio | %, instrument |
| `xtot(l)` | `XT(out,l)` | `COSTS(l)` | base-price value | % |
| `ptot(l)` | `PT(out,l)` | 1 | index | % |
| `xfac_i(f)` | `XFAC_I(f)` | `sum_i FACTOR(f,i)` | base-price value | % (closure-dependent) |
| `ffac_i(f)` | `FFAC_I(f)` | 1 | index | % (closure-dependent) |
| `p(c,s)` | `P(c.s)` | 1 | price | % |
| `xdem(c,s)` | `XDEM(c.s)` | `SALES(c,s)` | base-price value | % |
| `pfac(f,i)` | `PT(f,i)` | 1 | price | % |
| `pfac_f(i)` | `PT(va,i)` | 1 | price | % |
| `xfac(f,i)` | `XT(f,i)` | `FACTOR(f,i)` | base-price value | % (closure-dependent) |
| `afac(f,i)` | `AFAC(f,i)` (instrument); the tree's shifter `LAM(f,i)` is endogenous, tied by `LAM*AFAC = 1` | 1 | factor-using index | %, instrument |
| `ffac(f,i)` | `FFAC(f,i)` | 1 | index | % (closure-dependent) |
| `pcomp(c,u)` | `PT(c,u)` | 1 | price | % |
| `xcomp(c,u)` | `XT(c,u)` | `USE_S(c,u)` | base-price value | % |
| `x(c,s,u)` | `X(c.s,u)` | `USE(c,s,u)` | base-price value | % |
| - | `PA(c.s,u)`, `RATE(c.s,u)` | 1, 0 | price, rate | glue (no GEMSIM counterpart) |

The only `(change)` variable is `delB`. The names dictionary
(`compare/maps/horridge_simple_names.yaml`, ADR-0009) records this table, with
the index alignment (`p(c,s)` to `P(c.s)`, `z(i)` to `XT('out',i)`).

### Closures and numeraire

The TABMate closure (both cmf files) fixes `afac, ffac, fqexp, ftot, pfimp, phi,
xfac_i`; the rest is endogenous. In levels:

| | fixed | free |
|---|---|---|
| **mobcap** | `AFAC` (all f,i), `FFAC` (all f,i), `FQEXP`, `FTOT`, `PFIMP`, `PHI`, `XFAC_I` (both factors) | `FFAC_I` (both), `XT(f,i)` (both factors) |
| **fixcap** = mobcap + `swap xfac("capital",IND) = ffac("capital",IND)` + `swap ffac_i("capital") = xfac_i("capital")` | as mobcap, but `XT(Capital,i)` fixed instead of `FFAC(Capital,i)`, and `FFAC_I(Capital)` fixed instead of `XFAC_I(Capital)` | `FFAC(Capital,i)`, `XFAC_I(Capital)`, `FFAC_I(Labor)`, `XT(Labor,i)` |

`PHI = 1` is the numeraire. No Walras slack: the trade balance is free (`delB`
endogenous) and absorption is tied to GDP by `FTOT`, so no row is redundant;
`GDPEXP = GDPINC` follows from the others and is a check (GEMSIM: 1.171862 against
1.171861). The scratch solve is square and nonsingular in both closures. The
closure is a template field (`closure: Literal["fixcap", "mobcap"]`); the cmf
reader derives it from the `swap` lines, and the template rejects a cmf whose
exogenous list or swaps are not one of the two.

### Shocks (ADR-0003)

The shock lives in the shock block and is written as GEMPACK writes it: the
template's `apply_shock` step takes `{instrument: {cell: pct}}` from the run's
`run.cmf` and sets the instrument's `shock`-period level from its `check` level:

| TABLO shock | instrument | kind |
|---|---|---|
| `afac("Labor","srv") = -10`, `afac("Labor", IND) = uniform -2` | `AFAC(f,i)` | pct |
| `pfimp("mnf") = 10`, `pfimp = uniform 10` | `PFIMP(c)` | pct: `x (1 + x/100)` |
| `fqexp("agr") = 10` | `FQEXP(c)` | pct |
| `ftot("Gov") = 5` (0.5 on d050/d100) | `FTOT(l)` | pct |

`uniform v` over a set means every element; element names are matched without
case (`"srv"` and `"Srv"` both appear). A shock to an endogenous variable of the
chosen closure is an error, as in GEMSIM. A zero-data cell that is shocked
(`afac` uniform over IND hits Labor in no-labor industries) changes nothing, as in
GEMSIM.

### Comparison with GEMSIM

- Recipe: `base` (calibrate, not solved), `check` (replicate, solved, no shock),
  `shock` (solved), IPOPT on the square system with a zero objective, as
  `simple_open`.
- Reference: `sl4dump.har` of `reference(dataset, "gemsim", experiment=...)`.
- Percent to level: for every percent variable `L_ref = L_check*(1 + x/100)`;
  for `delB`, `BTOGDP_ref = BTOGDP_check + delB`. The base is our own solved
  `check` period, not the raw data, so the big datasets' float32 noise cancels
  (both sides then start at the same point).
- Values: `updated.har` USE and FACT against `P*X`, `P(c.dom)*XEXP` (the Exp
  column) and `PT(f,i)*XT(f,i)`: an independent check of price x quantity.
- Cells: every cell of the 24 variables of the variable map (all but `xgdp` until
  open question 1 is decided), exogenous ones included. Cells with a zero base
  level are excluded and their count is reported per variable.
- Metrics, per run and variable: max |percent gap| (percentage points), max
  relative level gap, and for `updated.har` max absolute and relative value gap.
  Task 8 writes them to `measurement.md` in this change, for all 27 runs, with
  GEMSIM's own accuracy summary from each console next to it.
- **Tolerance: none is set in this change.** Task 8 measures; the maintainer sets
  it (ADR-0008: a gap larger than GEMSIM's own accuracy is a Python bug until
  shown otherwise).

### Three datasets, no code changes

`HorridgeSimple(dataset=...)` finds the dataset with `equilibria.sources.
dataset_dir`, reads the one model HAR listed in its `source.yaml` (`simdata.har`,
`hugeD050.har`, `hugeD100.har`), takes COM = IND from header SEC and the users
from USR, and builds the same blocks; the sizes come from the data. The
experiment (shock and closure) comes from each reference's `run.cmf`, so the 27
parity cases are one parametrised test over `(dataset, experiment)`. d100 is
about 100 x 103 tree cells per node family (a few tens of thousands of rows);
its parity tests are marked `slow` and run locally if they do not fit CI.

## Feasibility check

Scratch script (scratchpad, not committed): numpy + `scipy.optimize.least_squares`
with every levels form above, `PA = P` substituted, calibrated from `simdata.har`.

| check | result |
|---|---|
| base point residual (5 sectors) | 7.1e-15 |
| system size, both closures | 230 rows x 230 unknowns, solves in about 1 s |
| 10 small-dataset runs (prod, pfimp, fqexp, ftot x fixcap, mobcap; fixcap, mobcap, tariff10), all variables but xgdp, vs `sl4dump.har` | worst 4.1e-6 percentage points (prod_mobcap); 4.7e-7 to 4.1e-6 by run |
| `updated.har` (prod_fixcap, ftot_mobcap, pfimp_fixcap): P*X, P*XEXP, PF*XF | max abs gap 2.3e-5 on values up to about 100 |
| `delB` (ftot runs: -0.008260) | gap 1e-9 |
| `xgdp`, prod_fixcap | GEMSIM 1.629718; Laspeyres 1.699161, Paasche 1.563230, Fisher 1.631173; Tornqvist quadrature K = 2, 4, 8, 16, 32: 1.6297433, 1.6297243, 1.6297195, 1.6297184, 1.6297181 |
| `xgdp`, prod_mobcap | GEMSIM 1.635857; quadrature K = 16, 32: 1.6358591, 1.6358580 (Richardson 1.6358576) |
| `xgdp`, pfimp/fqexp/ftot runs | 0 on both sides (no factor or technology change) |
| d050, d100 data | balanced to 7e-8 relative; SIGMA in {0, 1, 2} |

## The xgdp gap: evidence

The first scratch row for `xgdp` was the Laspeyres sum `XGDP = sum XF/AFAC`
(1.699161 against GEMSIM's 1.629718, prod_fixcap). Before any explanation,
four checks (scratchpad, prod_fixcap; same results on prod_mobcap):

1. **The TABLO.** `E_xgdp: VGDP*xgdp = sum{i,IND, sum{f,FAC, FACTOR(f,i)*
   [xfac(f,i)-afac(f,i)]}}`, with `Formula VGDP = sum{i,IND,VALADD(i)}`,
   `VALADD(i) = sum{f,FAC,FACTOR(f,i)}` and `Update FACTOR(f,i) =
   pfac(f,i)*xfac(f,i)`. Every pass recomputes VGDP from the updated FACTOR
   (console: "Update of 'FACTOR'" after each of the 5 Gragg passes). So the
   weights are current factor values: the differential of a Divisia index, not of
   a Laspeyres sum (whose weights are base-price quantities).
2. **GEMSIM's point in our levels rows.** All 230 rows evaluated at
   `base*(1 + x/100)` from `sl4dump.har`: one row above 1e-4, the xgdp row
   (-0.315); the next is 9.9e-7. Only the xgdp row is wrong.
3. **Our point against GEMSIM and the TABLO.** Every other variable matches cell
   by cell (worst 2.3e-6 points, `xexp(srv)`). An independent emulator of the
   linear TABLO (equations written literally, coefficients updated each step,
   Euler 8/16/32/64 + Richardson) reproduces every GEMSIM variable to 4.3e-5;
   its xgdp converges 1.621379, 1.625545, 1.627631, 1.628674 -> 1.629718. With
   the coefficients frozen at base it gives 1.659765: the updating of FACTOR and
   VGDP is what defines the number.
4. **A second solver.** Pyomo + IPOPT from the base and from a start jittered by
   -20 % to +30 % land on the scipy solution to 1.1e-13 (Laspeyres xgdp
   1.699161405 in all three): the levels solution is unique and solver-free.

Cause: the scratch xgdp row was the wrong levels form. With one shock
instrument the equilibrium is a curve in the shock size, so the Divisia level
is a well-defined function of the shock (not of the step count: the emulator
and the quadrature converge to GEMSIM's value); it is just not an algebraic
function of the end point. The template computes it by quadrature over K
solves along the shock (K = 32, about 1e-7), or leaves it out of parity
(open question 1). Fisher (1.631173) is its second-order approximation.

## Alternatives considered

- **Model-specific blocks named as the TABLO, no shared block** (one block per
  TABLO group: Armington, production, final demand). Simpler to read against
  `simple.tab`, no change to a shared block. Rejected as the default because
  AGENTS.md asks for a model-specific block only where no shared block covers the
  economics, and `CESTree` covers 8 equations once it has sigma = 1. Kept as
  open question 3.
- **`ArmingtonDual` for the dom/imp CES.** Rejected: one composite per good, not
  per (good, user).
- **Solve in percent changes (linearized) like GEMSIM.** Rejected: equilibria
  blocks are levels equations (the point of the port).
- **Base prices other than 1** (for example data-implied prices). Rejected:
  GEMSIM gives only percent changes, so nothing to match; prices of 1 make the
  calibration value shares.
- **xgdp as a Fisher index row.** Off by 1.5e-3 percentage points against GEMSIM;
  only acceptable if the maintainer excludes xgdp from parity.

## Verification

- Unit: HAR reader and calibration (base residual below 1e-12 on 5 sectors, below
  the data noise on d050/d100); cmf reader on all 27 `run.cmf`; `CESTree`
  sigma = 1 against the analytic Cobb-Douglas; the system is square in both
  closures on all 3 datasets; `check` replicates the base.
- Parity: 27 runs against `sl4dump.har` and `updated.har`, at the tolerance the
  maintainer sets after Task 8.
- `uv run pytest tests/templates/horridge_simple -q`; the existing `CESTree` and
  MANAGE tests unchanged.

## Task plan

Each task is one PR-sized step with its own test, in order.

1. **HAR reader** (`templates/horridge_simple/data.py`): dataset to arrays and
   sets. Test: 5-sector values; d050/d100 shapes; the TABLO balance assertion.
2. **cmf reader** (`cmf.py`): closure (from `swap` lines) and shocks (`uniform`,
   set names as "all elements", case-insensitive elements). Test: all 27
   `run.cmf`, expected closure and shock dicts.
3. **Calibration** (`calibration.py`): the parameter table and base levels above.
   Test: shares sum to 1; every levels row holds at base (residual below 1e-12 on
   5 sectors).
4. **`CESTree` sigma = 1**: Cobb-Douglas dual price `P*lam_top = prod (p/lam)^alpha`,
   requiring `sum alpha = 1` per parent (checked at build). Test: a 2-child tree
   at sigma = 1 against the analytic CD; existing `CESTree` and MANAGE tests pass.
   (The file is mapped to area `templates/simple_open` in `specs/areas.toml`; that
   PR adds the delta there.)
5. **Model-specific blocks** (`blocks.py`): `SourcePrices`, `ExportDemand`,
   `GoodsMarkets`, `FactorMarkets`, `Absorption`, `NationalAccounts`. Test: each
   block's rows at the base point; `uses` exact.
6. **Template, closures, dead cells** (`template.py`): the tree table, the
   `AgentPrices` glue, fixing cells with no row, `closure` field. Test: square in
   both closures on 3 datasets; `check` solves in 0 iterations from base.
7. **Shock step and recipe** (`steps.py`, `recipe.py`): the kinds above. Test: the
   shock changes only the `shock` period; a no-op or endogenous shock raises.
8. **Measurement** (no tolerance): the comparison harness (`parity.py`,
   `compare/maps/horridge_simple_names.yaml`) and a script that runs all 27 and
   writes `measurement.md`. Test: the harness on prod_fixcap (small). The
   maintainer sets the tolerance from this table.
9. **xgdp** per open question 1.
10. **Parity tests** at the set tolerance, parametrised over the 27 runs (d100
    `slow` if needed); CI groups refreshed; docs (`docs/site/guide/templates.md`,
    `docs/glossary.md`: Divisia index, ID01, `(change)` variable); the door or a
    `PENDING` entry (ADR-0012).

## Decisions (maintainer, 2026-11-30)

The open questions of the first version were answered as follows.

1. **xgdp**: computed as the chained (Tornqvist) index along the shock with
   K = 32 levels solves, and kept in parity.
2. **Tolerance**: none chosen here. Task 8 measures all 27 runs; the maintainer
   sets it.
3. **Blocks**: reuse `CESTree` and add its sigma = 1 (Cobb-Douglas) branch.
4. **Source prices**: `AgentPrices` with a fixed zero rate; its size on d100 is
   measured and reported.
5. **afac**: a separate instrument `AFAC(f,i)` and a link row
   `LAM(f,i)*AFAC(f,i) = 1` (model-specific, in `FactorMarkets`); every shock is
   then a plain percent change.
6. **xfac_i**: the plain quantity sum `XFAC_I(f) = sum_i XT(f,i)`. It is exact
   only while every industry pays the same price for a factor; a run that shocks
   `ffac(f,i)` would need the value-weighted (Divisia) form.
7. **Comparison base**: our own solved `check` period.
8. **d050/d100**: time and memory measured first; the maintainer then decides
   CI or local `slow`.
9. **Older runs**: fixcap, mobcap and tariff10 stay in parity (27 runs).
10. **Licence**: stays "to confirm".

## Decisions (maintainer, 2026-12-01, after Task 8)

11. **Tolerance**: every compared cell within 1e-4 percentage points and 1e-6
    relative in level; `updated.har` values within 2e-6 relative. The values
    bound is 2e-6 because GEMSIM itself is off the exact TABLO there: the step
    emulator (`scripts/horridge_simple/tablo_emulator.py`, Gragg's method,
    started from the same HAR data) puts GEMSIM's updated value 1.05e-6
    (d050 `ftot_fixcap`, `USE(S1,imp,S29)`), 1.03e-6 (d100 `fqexp_fixcap`,
    `USE(S30,imp,S32)`) and 1.14e-6 (d100 `ftot_mobcap`, `USE(S44,dom,S64)`)
    off it, and ours within 6.8e-8 in every `USE` cell. Started from our own
    check data, the emulator agrees with the template to about 1e-9 points.
12. **CI**: d050 and d100 run in CI; d100 takes three groups of its own, and
    the python suite's `max-groups` goes from 20 to 24.
