"""MANAGE's calibration as the blocks read it: dense arrays over GAMS's sets.

The values are GAMS's own (design, "Decision: read GAMS's calibrated values
first"): ``calibrate`` reshapes what ``load_bau`` read from ``GHA_BaU.gdx``
(solve units) into the arrays the blocks declare, in the order of the GDX's set
elements. It computes nothing that GAMS computed.

- ``values``: the parameters, and the GAMS sets a block reads as 0/1 arrays to
  select its rows (its ``$`` conditions).
- ``base``: the 2014 level of every variable.
- ``t0``: the 2014 levels an equation reads as numbers (``x.l(t0)``), as the
  parameters ``<var>_t0`` (design, "Periods and recipe").
- ``lag``: the levels of the year before (``x.l(t-1)``), as fixed variables
  ``<var>_lag`` (``LAGGED``): the debt rows read them. In the one-year run the
  year before is the base, so they are its levels.

The vintage: GAMS indexes the production tree by ``v`` (``old = v = {""}``, no
``new``, ``ifVint = 0``). Python drops that index everywhere (``domains_of``) and
``gams_key`` puts it back to compare a row with GAMS's. With old and new capital
(``ifVint = 1``) the data already name the cells of the new one apart (``vintages``).
Today this holds the production group (design, group A) and the make matrix and trade
(groups B and C), final demand (group D), factor markets (group I), the institutions,
government, funds and debt (groups E, F, G) and the capital, macro closure and
demography (groups H, J, K); later groups add their names.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from equilibria.templates.manage.data import BASE_YEAR, Cells, MANAGEData
from equilibria.templates.manage.vintages import has_vintages

# The model's sets, by the name the blocks use (model.inc's spelling); the GDX
# keeps the declaration's case (fppar), so they are matched case-insensitively.
SETS: tuple[str, ...] = (
    "fpNest", "fpPar", "a", "i", "aa", "em", "aagr", "n", "kNest", "oa", "h", "f",
    "fmAll", "actFmp", "actFp", "instTot", "inst", "cohorts", "entr", "g", "age",
    "emSrc", "polltype", "ghgInv", "lCov", "nipa",
)  # fmt: skip

# GAMS's domain of each variable the groups declare or read ("v": the vintage,
# dropped; model.inc:272-624). pxfacInd is declared over fpNest in GAMS and
# only exists for the additive parents: Python keeps it over fpPar.
VARIABLES: dict[str, tuple[str, ...]] = {
    "xfac": ("fpNest", "a", "v"),
    "pxfac": ("fpNest", "a", "v"),
    "pxfacInd": ("fpPar", "a", "v"),
    "lambdaxfac": ("fpNest", "a", "v"),
    # old and new capital (``vintages``): in the model only with them
    "xfacNew": ("fpNest", "a", "v"),
    "pxfacNew": ("fpNest", "a", "v"),
    "pxfacIndNew": ("fpPar", "a", "v"),
    "lambdaxfacNew": ("fpNest", "a", "v"),
    "chixFacVNew": ("v",),
    "oldCap": ("a",),
    "rrat": ("a",),
    "rrat1": ("a",),
    "xa": ("i", "aa"),
    "paf": ("i", "aa"),
    "px": ("a",),
    "pp": ("a",),
    "xp": ("a",),
    "xs": ("i",),
    "yieldLnd": ("a",),
    "tPrd": ("a",),
    "tpsb": ("a",),
    "tPhn": ("a",),
    "tEmi": ("em", "aa"),
    "emical": (),
    "chiEmiXP": ("em", "a"),
    # the emission tax (model.inc:1765-1787, 2611, 3425; ManageEmissionTax): in the
    # model only with an emission target
    "tEmi0": ("em", "aa"),
    "tEmiD0": (),
    "tEmiD1": ("em",),
    "tEmiD2": ("aa",),
    "tEmiM0": (),
    "tEmiM1": ("em",),
    "tEmiM2": ("aa",),
    "rtEmi": ("em", "aa"),
    "ygEmi": ("aa",),
    "ygEmiXP": ("a",),
    "chixFacF": ("fpNest",),
    "chixFacA": ("a",),
    "chixFacV": ("v",),
    "chixFacFA": ("fpNest", "a"),
    "chixFacL": (),
    "chixFacK": (),
    "chixFacKL": (),
    "chixFacFP": (),
    "chixFacNRG": (),
    "chixFacAgr": ("aagr", "fpNest"),
    # B. make matrix (model.inc:285-298, 683)
    "x": ("a", "i"),
    "p": ("a", "i"),
    "chiP": ("a", "i"),
    "ps": ("i",),
    "ElecMix": ("a", "i"),
    # C. trade (model.inc:296-297, 421-444, 601-666)
    "xat": ("i",),
    "pa": ("i",),
    "xd": ("i",),
    "pd": ("i",),
    "pda": ("i",),
    "xe": ("i",),
    "pe": ("i",),
    "pwe": ("i",),
    "xm": ("i",),
    "pwm": ("i",),
    "pma": ("i",),
    "tPaf": ("i", "aa"),
    "er": (),
    "tImp": ("i",),
    "tExp": ("i",),
    "tVat": ("i", "n"),
    "tmg": ("i", "n"),
    "pmarg": ("i",),
    "delst": ("i",),
    "pweROW": ("i",),
    "pwmROW": ("i",),
    # D. final demand (model.inc:127-145, 318-345, 550-551)
    "xak": ("oa", "kNest"),
    "pxak": ("oa", "kNest"),
    "lambdaOa": ("oa", "i", "kNest"),
    "cdeInt": ("h", "kNest"),
    "consScale": ("h",),
    "uh": ("h",),
    "mmuh": ("h",),
    "xakShr": ("oa", "kNest"),
    "hpop": ("h",),
    "yf": ("oa",),
    "xfd": ("oa",),
    "pf": ("oa",),
    # I. factor markets (model.inc:42-43, 166-178, 448-452, 470, 527, 567); the
    # second index of the supply tree is GAMS's fmp, every cell of which is in
    # actFmp, and its vintage vf (= {""}) is dropped as v
    "xfmSup": ("fmAll", "actFmp", "instTot", "v"),
    "pfmSup": ("fmAll", "actFmp", "instTot", "v"),
    "pfmSupD": ("fmAll", "actFmp", "instTot", "v"),
    "pxfac_preTax": ("actFp", "a", "v"),
    "facty": ("actFp",),
    "kapy": (),
    "unemp": (),
    "atFmSup": ("fmAll", "instTot", "v"),
    "pgdpmp": (),
    "pop": ("cohorts",),
    "tFac": ("a", "fpNest"),
    # E. institutions (model.inc:304-322, 376-393, 453)
    "yh": ("h",),
    "yhDsp": ("h",),
    "savh": ("h",),
    "pindh": ("h",),
    "aps": ("h",),
    "totTr": ("inst",),
    "entrY": ("entr",),
    "savEntr": ("entr",),
    "transfers": ("inst", "inst"),
    "xfmSupUpdateFac": ("fmAll", "instTot"),
    "corrFac": ("fpNest",),
    "chims": (),
    "chiTotTr": ("inst",),
    "chiTr": ("inst", "inst"),
    "chiTaxRedist": ("inst",),
    "YTaxRedist": (),
    "rowtransfers": ("inst",),
    # F. government (model.inc:356-374, 567-659)
    "yg": ("g",),
    "ygTot": (),
    "ygov": (),
    "gtax": (),
    "ygPit": ("h",),
    "ygCit": ("entr",),
    "ygPaf": ("i",),
    "primaryBalance": (),
    "fiscalBalance": (),
    "govBalance": (),
    "rgovBalance": (),
    "dgovtax": (),
    "tPIT": ("h",),
    "tCIT": ("entr",),
    "tPIT0": ("h",),
    "tPITD0": (),
    "tPITD1": ("h",),
    "tDr": (),
    "tPITM0": (),
    "tPITM1": ("h",),
    "tmAll": (),
    "tCIT0": ("entr",),
    "tCITD0": (),
    "tCITD1": ("entr",),
    "tCITM0": (),
    "tCITM1": ("entr",),
    "tVat0": ("i", "n"),
    "tVatD0": (),
    "tVatD1": ("i",),
    "tVatD2": ("n",),
    "tVatM0": (),
    "tVatM1": ("i",),
    "tVatM2": ("n",),
    "tPaf0": ("i", "aa"),
    "tPafD0": (),
    "tPafD1": ("i",),
    "tPafD2": ("aa",),
    "tPafM0": (),
    "tPafM1": ("i",),
    "tPafM2": ("aa",),
    # G. funds and debt (model.inc:310-334)
    "FundT": (),
    "FundP": (),
    "FundG": (),
    "FundF": (),
    "FundPrice": (),
    "FundPriceD": (),
    "interest": (),
    "debtNew": ("inst",),
    "debtStk": ("inst",),
    "debtStkT": (),
    "debtGDP": (),
    "debtPay": ("inst",),
    "debtInterest": ("inst",),
    "debtPrincipal": ("inst",),
    "avgDebtInt": ("inst",),
    "debtNewT": (),
    "chiFundG": (),
    "riskPrem": ("inst",),
    "rDebtStk": ("inst",),
    "rDebtStkT": (),
    # read by groups E-G, declared by groups H and J (model.inc:297, 341, 528)
    "rore": (),
    "rgdpmp": (),
    "gdpmp": (),
    "mdelst": ("i",),
    # H. capital (model.inc:339-352, 457-466)
    "prodInv": (),
    "kstocke": (),
    "kstock": (),
    "rorc": (),
    "ror": (),
    "kaps": (),
    "depr": (),
    "grK": (),
    "trent": (),
    "trentAvg": (),
    "deprA": ("a",),
    "epsRoRE": (),
    # J. macro (model.inc:354, 381-383, 520-545)
    "totExp": (),
    "rTotExp": (),
    "pexp": (),
    "totimp": (),
    "rtotimp": (),
    "pimp": (),
    "savf": (),
    "savfGDP": (),
    "walras": (),
    "bot": (),
    "botGDP": (),
    "cpi": (),
    # K. demography (model.inc:473-474)
    "popAge": ("age",),
    "deprate": ("cohorts",),
    # L. emissions, energy and land cover (model.inc:489-512). emiComm and
    # chiEmi are declared over i in GAMS and only exist for the goods of emSrc
    # (emiCommFlag): Python keeps them over emSrc; emiFact and chiEmiFac
    # (fpNest, aa in GAMS) only for the factors of actFp and the activities
    # (p_rhoEmiFac): Python keeps them over (actFp, a). The cells are the same.
    "emiComm": ("em", "emSrc", "aa"),
    "chiEmi": ("em", "emSrc", "aa"),
    "emiFact": ("em", "actFp", "a"),
    "chiEmiFac": ("em", "actFp", "a"),
    "emiXP": ("em", "a"),
    "emiSecA": ("em", "aa"),
    "emiTot": ("em",),
    "emiGHG": ("polltype",),
    "emiInv": ("ghgInv", "em"),
    "emiInt": ("polltype",),
    "dCarbon": ("fpNest", "lCov"),
    "lCovArea": ("fpNest", "lCov"),
    "nrgInt": (),
    "elyInt": (),
    # M. reporting (model.inc:531-540, 684-686); rshrGDP and nshrGDP are also
    # read by e_rshrGDPGov's condition (model.inc:3328)
    "rgdppc": (),
    "ggdppc": (),
    "gdpfc": (),
    "rgdpfc": (),
    "pgdpfc": (),
    "rshrGDP": ("oa",),
    "nshrGDP": ("oa",),
    "GdpCompShr": ("nipa",),
    "SectTot": (),
    "SectShr": ("aagr",),
    "dummy": (),
}

# The variables groups E, F and G declare (ADR-0005: each once). Each is free
# where GAMS leaves it free in the solve year and fixed at its level elsewhere
# (``<var>_free``, from ``data.fixed``): the rate rows' pins, the instruments
# (rowtransfers, chiTr, the tax shifters...) and the cells no row defines.
INSTITUTION_VARIABLES: tuple[str, ...] = (
    # E
    "yh", "yhDsp", "savh", "pindh", "aps", "totTr", "xfd", "entrY", "savEntr",
    "transfers", "xfmSupUpdateFac", "corrFac", "chims", "chiTotTr", "chiTr",
    "chiTaxRedist", "YTaxRedist", "rowtransfers",
    # F
    "yg", "ygTot", "ygov", "gtax", "ygPit", "ygCit", "ygPaf", "primaryBalance",
    "fiscalBalance", "govBalance", "rgovBalance", "dgovtax", "tPIT", "tCIT",
    "tVat", "tImp", "tExp", "tFac", "tPrd", "tpsb", "tPhn",
    "tPIT0", "tPITD0", "tPITD1", "tDr", "tPITM0", "tPITM1", "tmAll",
    "tCIT0", "tCITD0", "tCITD1", "tCITM0", "tCITM1",
    "tVat0", "tVatD0", "tVatD1", "tVatD2", "tVatM0", "tVatM1", "tVatM2",
    "tPaf0", "tPafD0", "tPafD1", "tPafD2", "tPafM0", "tPafM1", "tPafM2",
    # G
    "FundT", "FundP", "FundG", "FundF", "FundPrice", "FundPriceD", "interest",
    "debtNew", "debtStk", "debtStkT", "debtGDP", "debtPay", "debtInterest",
    "debtPrincipal", "avgDebtInt", "debtNewT", "chiFundG", "riskPrem", "rDebtStk",
    "rDebtStkT",
)  # fmt: skip

# The variables groups H, J and K declare, free or fixed as above. The closure
# of the 2015 solve is in these masks, not in the blocks: ``er`` (the
# numeraire), ``rgdpmp`` (the GDP target) and ``savfGDP`` are fixed, and
# ``chixFacL`` (e_rgdpmp's), ``kstock`` and ``popAge`` (the pins) free.
MACRO_GROUP_VARIABLES: tuple[str, ...] = (
    # H
    "prodInv", "kstocke", "kstock", "rorc", "rore", "ror", "kaps", "depr", "grK",
    "trent", "trentAvg", "atFmSup", "deprA", "epsRoRE",
    # J
    "totExp", "rTotExp", "pexp", "totimp", "rtotimp", "pimp", "gdpmp", "rgdpmp",
    "pgdpmp", "savf", "savfGDP", "er", "mdelst", "chixFacL", "walras", "bot",
    "botGDP", "cpi",
    # K
    "popAge", "pop", "hpop", "deprate",
)  # fmt: skip

# The variables the rows read that GAMS holds fixed in the 2015 solve and no
# group declares (``ManageInstruments``): the margins of the border prices
# (``tmg``, ``pmarg``, model.inc:2499-2703), the stock changes of the CET
# (``delst``: ifDelSt = 0), the world prices (``pweROW``, ``pwmROW``) and the
# emission instruments of the production rows (``tEmi``, ``emical``,
# ``chiEmiXP``). None is a CONVERT column; each is free or fixed by its mask
# like any other, so a free cell would show in the squareness test.
INSTRUMENT_VARIABLES: tuple[str, ...] = (
    "tmg", "pmarg", "delst", "pweROW", "pwmROW", "tEmi", "emical", "chiEmiXP",
)  # fmt: skip

# The variables ``ManageEmissionTax`` declares, free or fixed as above.
EMISSION_TAX_VARIABLES: tuple[str, ...] = (
    "tEmi0", "tEmiD0", "tEmiD1", "tEmiD2", "tEmiM0", "tEmiM1", "tEmiM2", "rtEmi",
    "ygEmi", "ygEmiXP",
)  # fmt: skip

# The variables ``ManageVintages`` declares, free or fixed as above.
VINTAGE_VARIABLES: tuple[str, ...] = ("oldCap", "rrat", "rrat1", "chixFacVNew")
# Parameters read only with old and new capital.
VINTAGE_PARAMETERS: dict[str, tuple[str, ...]] = {
    "p_alphaXfacNew": ("fpNest", "fpPar", "a", "v"),
    "p_sigmaXFacNew": ("fpPar", "a", "v"),
    "p_invElas": ("a",),
}

# The variables groups L and M declare, free or fixed as above: every row
# defines one of them and no core row reads them (design, role R). chiEmi and
# chiEmiFac, the emission shifters of e_emiComm and e_emiFact, are fixed in
# 2015 (and read by no core row, unlike ManageInstruments' emical, chiEmiXP).
REPORTING_VARIABLES: tuple[str, ...] = (
    # L
    "emiComm", "chiEmi", "emiFact", "chiEmiFac", "emiXP", "emiSecA", "emiTot",
    "emiGHG", "emiInv", "emiInt", "dCarbon", "lCovArea", "nrgInt", "elyInt",
    # M
    "rgdppc", "ggdppc", "gdpfc", "rgdpfc", "pgdpfc", "rshrGDP", "nshrGDP",
    "GdpCompShr", "SectTot", "SectShr", "dummy",
)  # fmt: skip

# The levels of the year before (``x.l(t-1)``) the rows of groups E-G read,
# as the fixed variables ``<var>_lag``: the debt stock (e_DebtStk,
# e_debtPrincipal, model.inc:2101, 2131), the history of new debt
# (e_avgDebtInt, :2135-2143), last year's government income (the smoothing of
# e_interest, :2079) and the sign of last year's rate (the rate rows,
# :2618-2638); and those of groups H and K: the capital stock, depreciation and
# productive investment (e_kstock, :3558-3575), the population by age and of
# working age (e_popAge, e_Birth, :2184-2196); and those of groups L and M:
# the factor use and land cover of last year (e_lCovArea, e_dCarbon,
# :3438-3484) and real GDP per capita (e_ggdppc, :3283).
LAGGED: tuple[str, ...] = (
    "debtStk", "debtNew", "interest", "riskPrem", "rDebtStk", "ygov", "tPIT",
    "tCIT", "tVat", "tPaf", "kstock", "depr", "prodInv", "popAge", "pop",
    "xfac", "lCovArea", "rgdppc",
)  # fmt: skip

# The two sums of e_avgDebtInt over the years before last year (blocks/funds.py):
# the weights of the debt issued then, and weight x interest x risk premium.
# ``steps.advance_year`` fills them.
DEBT_HISTORY: tuple[str, ...] = ("debtWeight_past", "debtWeightedInt_past")

# GAMS's domain of each parameter ("t": the year, read at the base year; every
# one of these is the same in 2014 and 2015 in GHA, which ``_check_year_free``
# asserts).
PARAMETERS: dict[str, tuple[str, ...]] = {
    "p_alphaXfac": ("fpNest", "fpPar", "a", "v"),
    "p_sigmaXFac": ("fpPar", "a", "v"),
    "p_chiPA": ("i",),
    "p_as": ("a", "i", "t"),
    "p_rhoEmiXP": ("em", "a"),
    "p_phiEmiXP": ("em", "a", "t"),
    "p_phiEmi": ("em", "emSrc", "aa"),
    "p_phiEmiFac": ("em", "actFp", "a"),
    # B. make matrix
    "p_ap": ("a", "i", "t"),
    "p_gammaP": ("a", "i", "t"),
    "p_omegaP": ("a",),
    "p_sigmaS": ("i",),
    "p_chiPs": ("i",),
    # C. trade
    "p_ad": ("i", "t"),
    "p_am": ("i", "t"),
    "p_gammaMd": ("i", "t"),
    "p_gammaMm": ("i", "t"),
    "p_sigmaM": ("i",),
    "p_gd": ("i", "t"),
    "p_ge": ("i", "t"),
    "p_gammaXd": ("i", "t"),
    "p_gammaXe": ("i", "t"),
    "p_omegaX": ("i",),
    "p_chiPMa": ("i",),
    "p_chiPDa": ("i",),
    "p_chiPD": ("i",),
    "p_chiPE": ("i",),
    "p_chiPWE": ("i",),
    "p_gammaPWE": ("i", "t"),
    "p_etaE": ("i",),
    "p_chiE": ("i", "t"),
    "p_omegaM": ("i",),
    # D. final demand
    "p_afk": ("oa", "kNest", "kNest", "t"),
    "p_af": ("oa", "i", "kNest", "t"),
    "p_sigmaC": ("oa", "kNest"),
    "p_akf": ("oa", "kNest", "t"),
    "p_sigmaF": ("f",),
    "p_pafini": ("i", "h"),
    "p_yf0": ("oa", "t"),
    # I. factor markets (the tree's cells outside actFmp are never read)
    "p_omegaFmp": ("fmAll", "v"),
    "p_epsFmp": ("fmAll", "v"),
    "p_epsFmA": ("fmAll", "actFmp", "v"),
    "p_gammaFmp": ("fmAll", "actFmp", "instTot", "v", "t"),
    "p_chiFac": ("inst", "actFmp", "t"),
    # E-G. institutions, funds (model.inc:1629-1650, 1909, 1961-1979, 2085)
    "p_aSav": ("h", "t"),
    "p_omegaSav": ("h",),
    "p_aSavEntr": ("entr", "t"),
    "p_omegaSavEntr": ("entr",),
    "p_aFundG": ("t",),
    "p_omegaFund": ("t",),
    "p_sigmaFInt": (),
    "p_chiDebtNew": ("inst", "t"),
    # H, K. capital and demography (model.inc:1132-1134, 1176-1177; inv is a
    # subset of oa)
    "p_chiRor": ("t",),
    "p_phiPcInv": ("oa", "t"),
    "p_nonProdInv": ("oa", "t"),
    "p_pop0": ("cohorts",),
    "p_hpop0": ("h",),
    # L. emissions and land cover (model.inc:3375-3500): the emission
    # coefficients, the GHG weights, carbon contents and the land transitions
    "p_rhoEmi": ("em", "emSrc", "aa"),
    "p_rhoEmiFac": ("em", "actFp", "a"),
    "p_emiConv": ("em", "polltype"),
    "carbCnt": ("fpNest", "lCov"),
    "lndTransMat": ("fpNest", "lCov", "lCov"),
}

# Parameters read at the solve year: the 2015 rows read them there and they
# differ from 2014. ``p_gammaFundF`` is assigned at t0 only (inical.inc:1751;
# reBench.inc:99-103 is commented out), so its 2015 value is 0: the e_FundF
# mystery (blocks/funds.py).
SOLVE_YEAR_PARAMETERS: dict[str, tuple[str, ...]] = {"p_gammaFundF": ("t",)}

# Fixed variables the 2015 rows read as numbers, held at 2015 only (no 2014
# record): the birth and survival rates of e_Birth and e_popAge
# (model.inc:2184-2196). ``_solve_year_fixed`` checks they are fixed.
SOLVE_YEAR_FIXED: dict[str, tuple[str, ...]] = {
    "brateU": ("t",),
    "drate": ("age", "t"),
}

# The value GHA_BaU.gdx stores for capAccClosure: the acronym savfExoRel
# (gui_baseline_one_year.gms:51 "Fixed as nominal GDP Share" -> opt.inc:385),
# the branch e_savf and e_rore are written for. The number is GAMS's acronym
# index (164) x 1e301, not a name: ``gdxdump GHA_BaU.gdx symb=capAccClosure``
# prints ``Scalar capAccClosure / savfExoRel /``. It can change with the GAMS
# version or upstream edits, so the guard at the use site fails closed. The GDX
# reader (equilibria.babel.gdx) does not expose the acronym table.
SAVF_EXO_REL = 1.64e303

# parameters with cells outside the domains above, which no row reads:
# p_sigmaXFac is also given for nodes that are no parent, p_gammaFmp for the
# factors of fmp outside actFmp, carbCnt for the labels f-AEZ3_0... that are
# no node (the land rows run over actHa)
NOT_STRICT = frozenset({"p_sigmaXFac", "p_sigmaXFacNew", "p_gammaFmp", "carbCnt"})

# Variables GAMS holds fixed in the solve (bh, eh: the CDE's parameters,
# calCDE.inc), read as parameters at the base year (``_fixed_parameters``
# checks that every cell is fixed and the same in both years).
FIXED_PARAMETERS: dict[str, tuple[str, ...]] = {
    "bh": ("h", "kNest", "t"),
    "eh": ("h", "kNest", "t"),
}

# GAMS sets a block reads as 0/1 arrays: name in the GDX -> the domain here.
INDICATORS: dict[str, tuple[str, ...]] = {
    "flagXfac": ("fpNest", "a", "v"),
    "isAdditiveCes": ("fpPar",),
    "fpTop": ("fpPar",),
    "aact": ("a",),
    "fpNestI": ("fpNest",),
    "l": ("fpNest",),
    "cap": ("fpNest",),
    "fp": ("fpNest",),
    "nrgFac": ("fpNest",),
    "actHa": ("fpNest",),
    "mapAagr": ("aagr", "a"),
    "emiFlag": ("em", "aa"),
    "iDom": ("i",),
    "iImp": ("i",),
    "iArm": ("i",),
    "iExp": ("i",),
    "iAct": ("i",),
    "aaIn": ("aa",),
    "aElec": ("a",),
    "iElec": ("i",),
    # D. final demand
    "akFact": ("oa", "kNest"),
    "consCont": ("oa", "kNest"),
    "xakAct": ("oa", "kNest"),
    "topKNest": ("kNest",),
    "map_i_knest": ("i", "kNest"),
    # I. factor markets
    "fmPar": ("fmAll",),
    "fmA": ("fmAll",),
    "isAdditiveCet": ("fmAll",),
    # E-G. institutions
    "instfd": ("inst",),
    "instf": ("inst",),
    "instd": ("inst",),
    "gov": ("inst",),
    "row": ("inst",),
    "dinst": ("inst",),
    "natres": ("fpNest",),
    "actLnd": ("fpNest",),
    "ginv": ("oa",),
    # H-K. investment, demography
    "inv": ("oa",),
    "mapAge": ("age", "cohorts"),
    # L-M. emissions, land cover, reporting
    "emiCommFlag": ("em", "emSrc", "aa"),
    "ema": ("em",),
    "lCovMng": ("lCov",),
    "lCovUnMng": ("lCov",),
    "lCovDrv": ("lCov",),
    "crops": ("a",),
    "anim": ("a",),
    "frs": ("a",),
    "e": ("i",),
    "mapn": ("oa", "nipa"),
}

# Equation families GAMS indexes by the vintage, as the last index
# (gha2015_dict.txt: e_xfac(c-pdr,a-pdr,"",2015)).
WITH_VINTAGE = frozenset(
    {"e_xfac", "e_pxfac", "e_pxfacInd", "e_pap", "e_lambdaxfac", "e_xpNew"}
    | {"e_xfmSup", "e_pfmSup", "e_pfmSupD", "e_xfacFp", "e_pxfac_preTax"}
    | {"e_atCap"}
)


@dataclass(frozen=True)
class Calibration:
    sets: dict[str, tuple[str, ...]]
    values: dict[str, Any]
    base: dict[str, Any]
    lag: dict[str, Any] = field(default_factory=dict)
    t0: dict[str, Any] = field(default_factory=dict)

    @property
    def vintages(self) -> bool:
        """Whether capital is old and new."""
        return float(self.values["ifVint"]) != 0

    def block_inputs(self) -> dict[str, dict[str, Any]]:
        """``values`` and ``start`` of a level block: the parameters with the
        ``<var>_t0``, the base levels with the ``<var>_lag``."""
        return {
            "values": {**self.values, **self.t0},
            "start": {**self.base, **self.lag},
        }


def domains_of(name: str) -> tuple[str, ...]:
    """The domains of variable ``name`` in Python (GAMS's, the vintage dropped)."""
    return tuple(d for d in VARIABLES[name] if d != "v")


def gams_cell(name: str, key: tuple[str, ...]) -> tuple[str, ...]:
    """The GAMS key (year dropped) of the Python cell ``name(key)``: the vintage
    ``""`` put back where GAMS's domain has ``v``."""
    rest = iter(key)
    return tuple("" if d == "v" else next(rest) for d in VARIABLES[name])


def gams_key(family: str, key: tuple[str, ...]) -> tuple[str, ...]:
    """The GAMS index (year dropped) of the Python row ``family(key)``."""
    return (*key, "") if family in WITH_VINTAGE else key


def _array(
    cells: Mapping[tuple[str, ...], float],
    domains: tuple[str, ...],
    sets: Mapping[str, tuple[str, ...]],
    *,
    what: str,
    year: str | None = None,
    strict: bool = True,
) -> np.ndarray:
    """Dense array of ``cells`` (GAMS keys) over ``domains`` less ``v`` and
    ``t``; ``t`` is read at ``year``. A key outside the sets raises when
    ``strict``, and is left out otherwise."""
    kept = [d for d in domains if d not in ("v", "t")]
    pos = {d: {e: k for k, e in enumerate(sets[d])} for d in kept}
    out = np.zeros(tuple(len(sets[d]) for d in kept))
    for key, value in cells.items():
        if len(key) != len(domains):
            raise ValueError(f"{what}{key}: expected the domains {domains}")
        idx: list[int] = []
        for d, e in zip(domains, key, strict=True):
            if d == "v":
                if e != "":
                    raise NotImplementedError(f"{what}{key}: one vintage only")
            elif d == "t":
                if e != year:
                    break
            elif e in pos[d]:
                idx.append(pos[d][e])
            elif strict:
                raise ValueError(f"{what}{key}: {e!r} is not in {d}")
            else:
                break
        else:
            out[tuple(idx)] = value
    return out


def _lower(table: Mapping[str, Any]) -> dict[str, Any]:
    """``table`` keyed by the lower-case name: GAMS names are case-insensitive,
    and the GDX keeps the declaration's case."""
    return {k.lower(): v for k, v in table.items()}


def to_arrays(
    levels: Mapping[str, Cells], sets: Mapping[str, tuple[str, ...]]
) -> dict[str, np.ndarray]:
    """The variables of ``VARIABLES`` in ``levels`` (``{name: {GAMS key without
    the year: level}}``, as ``load_bau(...).base`` or ``gams_levels``), dense."""
    by_name = _lower(levels)
    return {
        name: _array(by_name.get(name.lower(), {}), dom, sets, what=name)
        for name, dom in VARIABLES.items()
    }


def _check_switches(
    params: Mapping[str, Cells], sets: Mapping[str, tuple[tuple[str, ...], ...]]
) -> None:
    """What the production rows leave out must be off in the data."""
    for flag in ("ifEnTech", "ifDmg", "ifAirPollDmg"):
        value = params.get(flag.lower(), {}).get((), 0.0)
        if value != 0:
            raise NotImplementedError(f"{flag} = {value}: only {flag} = 0 is written")
    if sets["v"] != (("",),) or sets["old"] != (("",),) or sets.get("new"):
        raise NotImplementedError(f"vintages {sets['v']}: one vintage only")
    if has_vintages(params):
        if params.get("ifvintupdate", {}).get((), 0.0) == 0:
            raise NotImplementedError(
                "updateOldVintage is off: with old and new capital, last year's new "
                "capital must join the old one (run GAMS with updateOldVintage on)"
            )
        if params.get("ifsectspecinv", {}).get((), 0.0) != 0:
            raise NotImplementedError(
                "sectSpecInv is on: investment demand by activity is not written"
            )
    for name in ("fpParTc",):  # twist (model.inc:1263-1270)
        if sets.get(name.lower()):
            raise NotImplementedError(f"{name} is not empty: the twist is not written")
    if any(params.get("p_markupnoncomp", {}).values()):
        raise NotImplementedError("p_markUpNonComp is not written (model.inc:1300)")
    # the additive CES/CET of the make matrix and trade (model.inc:1544-1575,
    # 2519-2551, 2660-2700) and the emission taxes in agent prices (:2647)
    if sets.get("addcest"):
        raise NotImplementedError(
            "addCest is not empty: the additive CES is not written"
        )
    has_emi = params.get("hasemit", {}).get((), 0.0)
    if has_emi != 0:
        raise NotImplementedError(
            f"hasEmiT = {has_emi}: e_paf's emission term is not written"
        )


def _fixed(data: MANAGEData, name: str, key: tuple[str, ...]) -> bool:
    return (*key, data.solve_year) in data.fixed.get(name, {})


def _lambda_free(
    data: MANAGEData,
    sets: Mapping[str, tuple[str, ...]],
    gdx_sets: Mapping[str, tuple[tuple[str, ...], ...]],
) -> np.ndarray:
    """1 where ``lambdaxfac`` is free in the solve year: the rows of
    ``e_lambdaXfac`` (``lambdaXfac.range ne 0``, model.inc:1428). iterloop.inc:88-115
    fixes a cell when every shifter that enters it is fixed; dmgAir and dmgPrd do
    not enter (ifAirPollDmg = ifDmg = 0) and no cell has ``.scale = 999``."""
    members = {
        k: {e for (e,) in gdx_sets[k]}
        for k in ("actfpnest", "l", "cap", "fp", "nrgfac")
    }
    agr: dict[str, list[str]] = {}
    for g, a in gdx_sets["mapaagr"]:
        agr.setdefault(a, []).append(g)
    nodes, acts = sets["fpNest"], sets["a"]
    out = np.zeros((len(nodes), len(acts)))
    for n, a, _v in gdx_sets["flagxfac"]:
        if n not in members["actfpnest"]:
            continue
        lab, cap = n in members["l"], n in members["cap"]
        fixed = (
            _fixed(data, "chixFacF", (n,))
            and _fixed(data, "chixFacA", (a,))
            and _fixed(data, "chixFacV", ("",))
            and _fixed(data, "chixFacFA", (n, a))
            # with GDP free GAMS fixes chixFacL and these cells at the product of
            # their shifters; here their row gives that product
            and (not lab or (_fixed(data, "chixFacL", ()) and not data.gdp_free))
            and (not cap or _fixed(data, "chixFacK", ()))
            and (not (cap or lab) or _fixed(data, "chixFacKL", ()))
            and (n not in members["fp"] or _fixed(data, "chixFacFP", ()))
            and (n not in members["nrgfac"] or _fixed(data, "chixFacNRG", ()))
            and all(_fixed(data, "chixFacAgr", (g, n)) for g in agr.get(a, ()))
        )
        if not fixed:
            out[nodes.index(n), acts.index(a)] = 1.0
    return out


def _check_factor_rows(
    params: Mapping[str, Cells],
    gdx_sets: Mapping[str, tuple[tuple[str, ...], ...]],
    base: Mapping[str, Cells],
) -> None:
    """What ``ManageFactorSupply`` leaves out must be off in the data: the sticky
    wage (model.inc:2814), the short-run intensive margin (:2745), a second
    vintage of factors, a nest with two parents for one factor (e_xfmSup's
    branches assume one, :2808), and e_xfmsupTot (:2887), whose rows exist for
    a factor no institution owns a share of."""
    if any(params.get("p_stickywage", {}).values()):
        raise NotImplementedError(
            "p_stickyWage is not empty: the sticky wage is not written"
        )
    short = params.get("isshortrun", {}).get((), 0.0)
    if short != 0:
        raise NotImplementedError(f"isShortRun = {short}: only the long run is written")
    if (
        gdx_sets["vf"] != (("",),)
        or gdx_sets["oldf"] != (("",),)
        or gdx_sets.get("newf")
    ):
        raise NotImplementedError(f"factor vintages {gdx_sets['vf']}: one only")
    seen: dict[tuple[str, str], str] = {}
    for child, parent, factor in gdx_sets["fmnesting"]:
        other = seen.setdefault((child, factor), parent)
        if other != parent:
            raise NotImplementedError(
                f"{child} has two parents for {factor} ({other}, {parent}): "
                "e_xfmSup's branches are written for one"
            )
    owned = {
        f
        for (_i, f, t), v in params.get("p_chifac", {}).items()
        if v != 0 and t == BASE_YEAR
    }
    levels = _lower(base).get("xfmsup", {})
    lone = sorted(
        {f for (_node, f, inst, _v), x in levels.items()
         if inst == "sumInst" and x != 0 and f not in owned}
    )  # fmt: skip
    if lone:
        raise NotImplementedError(
            f"no institution owns {lone}: e_xfmsupTot is not written"
        )


def _check_year_free(params: Mapping[str, Cells], years: tuple[str, ...]) -> None:
    """``PARAMETERS`` are read at ``BASE_YEAR`` but a solve reads them at its own
    year (``e_yieldLnd``, ``e_pp``): they must be the same in every year."""
    for name, dom in PARAMETERS.items():
        if "t" not in dom:
            continue
        at = dom.index("t")
        by_year: dict[str, dict[tuple[str, ...], float]] = {}
        for key, value in params.get(name.lower(), {}).items():
            by_year.setdefault(key[at], {})[(*key[:at], *key[at + 1 :])] = value
        base = by_year.get(BASE_YEAR, {})
        for year in years[1:]:
            solve = by_year.get(year, {})
            diff = sorted(
                k
                for k in base.keys() | solve.keys()
                if base.get(k, 0.0) != solve.get(k, 0.0)
            )
            if diff:
                raise ValueError(
                    f"{name} differs between {BASE_YEAR} and {year} "
                    f"({len(diff)} cells, e.g. {diff[0]}): the calibration reads "
                    f"{BASE_YEAR}"
                )


def _check_tree_rows(
    values: Mapping[str, np.ndarray],
    sets: Mapping[str, tuple[str, ...]],
    gdx_sets: Mapping[str, tuple[tuple[str, ...], ...]],
) -> None:
    """``CESTree`` writes a row where a share is non-zero; GAMS writes it where
    ``flagXFac`` and ``aact`` hold and ``actfPNest`` has the node
    (model.inc:1253, 1307, 1361). The two must give the same rows."""
    nodes, parents, acts = sets["fpNest"], sets["fpPar"], sets["a"]
    alpha = values["p_alphaXfac"]
    ours = {
        "e_xfac": {
            (nodes[i], acts[k])
            for i, k in zip(*np.nonzero(alpha.sum(axis=1)), strict=True)
        },
        "e_pxfac": {
            (parents[j], acts[k])
            for j, k in zip(*np.nonzero(alpha.sum(axis=0)), strict=True)
        },
    }
    additive = {p for p, f in zip(parents, values["isAdditiveCes"], strict=True) if f}
    ours["e_pxfacInd"] = {(p, a) for p, a in ours["e_pxfac"] if p in additive}
    act = {n for (n,) in gdx_sets["actfpnest"]}
    live = {a for (a,) in gdx_sets["aact"]}
    rows = {(n, a) for n, a, _v in gdx_sets["flagxfac"] if n in act and a in live}
    has_share = {
        (nodes[i], acts[k]) for i, k in zip(*np.nonzero(alpha.sum(axis=1)), strict=True)
    }
    gams = {
        "e_xfac": rows & has_share,
        "e_pxfac": {(n, a) for n, a in rows if n in parents},
    }
    gams["e_pxfacInd"] = {(p, a) for p, a in gams["e_pxfac"] if p in additive}
    for fam, cells in ours.items():
        if cells != gams[fam]:
            extra, missing = sorted(cells - gams[fam]), sorted(gams[fam] - cells)
            raise ValueError(
                f"{fam}: CESTree's rows (non-zero p_alphaXfac) differ from GAMS's "
                f"(flagXFac, aact, actfPNest): {len(extra)} extra {extra[:3]}, "
                f"{len(missing)} missing {missing[:3]}"
            )


def _check_trade_rows(
    values: Mapping[str, np.ndarray], sets: Mapping[str, tuple[str, ...]]
) -> None:
    """``ArmingtonDual`` and ``CETDual`` write a row where a share is non-zero;
    GAMS writes ``e_xdd`` over ``iDom``, ``e_xm`` over ``iImp``, ``e_xat`` and
    ``e_pa`` over ``iArm`` (model.inc:2512-2535), ``e_xds`` over ``iDom``,
    ``e_eds`` over ``iExp`` and ``e_ps`` over ``iAct`` (:2660-2682). The two
    must give the same rows."""
    goods = sets["i"]

    def where(arr: np.ndarray) -> set[str]:
        return {goods[k] for k in np.nonzero(arr)[0]}

    pairs = (
        ("p_ad", where(values["p_ad"]), "iDom"),
        ("p_am", where(values["p_am"]), "iImp"),
        ("p_ad or p_am", where(values["p_ad"]) | where(values["p_am"]), "iArm"),
        ("p_gd", where(values["p_gd"]), "iDom"),
        ("p_ge", where(values["p_ge"]), "iExp"),
        ("p_gd or p_ge", where(values["p_gd"]) | where(values["p_ge"]), "iAct"),
    )
    for share, ours, gams_set in pairs:
        gams = where(values[gams_set])
        if ours != gams:
            raise ValueError(
                f"{share} is non-zero on goods other than {gams_set}: "
                f"{sorted(ours - gams)} extra, {sorted(gams - ours)} missing"
            )


def _agent_cells(
    params: Mapping[str, Cells], sets: Mapping[str, tuple[str, ...]], values: Mapping
) -> np.ndarray:
    """1 on the rows of ``e_paf`` and the terms of ``e_xat``: ``iArm(i)``,
    ``aaIn(aa)`` and ``sam(i,aa)`` non-zero (model.inc:2513, 2644)."""
    goods, agents = sets["i"], sets["aa"]
    arm = {goods[k] for k in np.nonzero(values["iArm"])[0]}
    inside = {agents[k] for k in np.nonzero(values["aaIn"])[0]}
    cells = {
        key: 1.0
        for key, v in params["sam"].items()
        if v != 0 and key[0] in arm and key[1] in inside
    }
    return _array(cells, ("i", "aa"), sets, what="sam")


def _rate_free(data: MANAGEData, cells: np.ndarray, sets: Mapping) -> np.ndarray:
    """1 where ``tPaf`` is free in the solve year, on the rows of ``e_paf``
    (iterloop.inc fixes every rate but those of the goods GHA does not
    produce, which ``e_tPaf`` defines)."""
    goods, agents = sets["i"], sets["aa"]
    out = np.zeros_like(cells)
    for k, j in zip(*np.nonzero(cells), strict=True):
        if not _fixed(data, "tPaf", (goods[k], agents[j])):
            out[k, j] = 1.0
    return out


def _fixed_parameters(
    data: MANAGEData, sets: Mapping[str, tuple[str, ...]]
) -> dict[str, np.ndarray]:
    """``FIXED_PARAMETERS`` as arrays at ``BASE_YEAR``: every cell must be fixed
    in every year, at the same level (the solve reads them as constants)."""
    fixed, base = _lower(data.fixed), _lower(data.base)
    out: dict[str, np.ndarray] = {}
    for name, dom in FIXED_PARAMETERS.items():
        cells = fixed.get(name.lower(), {})
        for key in base.get(name.lower(), {}):
            levels = [cells.get((*key, y)) for y in data.years]
            if None in levels or len(set(levels)) != 1:
                raise ValueError(
                    f"{name}{key}: not fixed at one level in {data.years} "
                    f"({levels}); the blocks read it as a parameter"
                )
        out[name] = _array(cells, dom, sets, what=name, year=BASE_YEAR)
    return out


def _check_energy_shifter(data: MANAGEData) -> None:
    """The demand tree does not write ``(1 + lambdaNRG(t)) $ e(i)``
    (model.inc:2321, 2343): it must be fixed at 0 in every year."""
    cells = _lower(data.fixed).get("lambdanrg", {})
    for year in data.years:
        if cells.get((year,)) != 0.0:
            raise NotImplementedError(
                f"lambdaNRG({year}) = {cells.get((year,))} (fixed at 0 is written): "
                "the energy shifter of the demand tree is not written"
            )


def _cells(arr: np.ndarray, *labels: tuple[str, ...]) -> set[tuple[str, ...]]:
    return {
        tuple(lab[i] for lab, i in zip(labels, pos, strict=True))
        for pos in zip(*np.nonzero(arr), strict=True)
    }


def _check_demand_rows(
    values: Mapping[str, np.ndarray],
    sets: Mapping[str, tuple[str, ...]],
    gdx_sets: Mapping[str, tuple[tuple[str, ...], ...]],
) -> None:
    """The demand tree (``CESTree``) writes ``e_xak`` where a nest share
    ``p_afk`` is non-zero, ``e_xaoa`` where a good share ``p_af`` is, and
    ``e_pxak`` where a nest has a child; GAMS writes them over ``consCont``,
    ``xaact`` and ``xakAct`` (model.inc:2303, 2315, 2335), with the terms of
    ``e_xaoa`` over ``map_i_knest``. ``CDEDemand`` writes ``e_xakShr`` over
    ``akFact``, GAMS over ``xakAct`` x ``topKNest`` (:2256). Each pair must give
    the same rows, extra and missing."""
    owners, nests, goods = sets["oa"], sets["kNest"], sets["i"]
    afk, af = values["p_afk"], values["p_af"]
    top = {k for (k,) in gdx_sets["topknest"]}
    live = set(gdx_sets["xakact"])
    leaves = _cells((af != 0).any(axis=2), owners, goods)
    ours = {
        "e_xak": _cells((afk != 0).any(axis=2), owners, nests),
        "e_xaoa": {(i, o) for o, i in leaves},
        "e_pxak": _cells((afk != 0).any(axis=1), owners, nests)
        | _cells((af != 0).any(axis=1), owners, nests),
        "e_xakShr": _cells(values["akFact"], owners, nests),
    }
    gams = {
        "e_xak": set(gdx_sets["conscont"]),
        "e_xaoa": {(i, o) for i, o in gdx_sets["xaact"] if o in owners},
        "e_pxak": live,
        "e_xakShr": {(o, k) for o, k in live if k in top},
    }
    source = {
        "e_xak": ("non-zero p_afk", "consCont"),
        "e_xaoa": ("non-zero p_af", "xaact"),
        "e_pxak": ("a nest with a child", "xakAct"),
        "e_xakShr": ("akFact", "xakAct x topKNest"),
    }
    for fam, cells in ours.items():
        if cells != gams[fam]:
            extra, missing = sorted(cells - gams[fam]), sorted(gams[fam] - cells)
            ref, theirs = source[fam]
            raise ValueError(
                f"{fam}: the blocks' rows ({ref}) differ from GAMS's ({theirs}): "
                f"{len(extra)} extra {extra[:3]}, {len(missing)} missing {missing[:3]}"
            )
    edges = {(i, k) for _o, i, k in _cells(af, owners, goods, nests)}
    stray = sorted(edges - set(gdx_sets["map_i_knest"]))
    if stray:
        raise ValueError(f"p_af has edges outside map_i_knest: {stray[:3]}")


def _check_institution_rows(
    data: MANAGEData,
    params: Mapping[str, Cells],
    gdx_sets: Mapping[str, tuple[tuple[str, ...], ...]],
) -> None:
    """What ``ManageIncome``, ``ManageGovernment`` and ``ManageFunds`` leave out
    must be off in the data: ``mapInst`` other than the identity (the rows
    sum over it as one), the markups and R&D spending of e_entrY
    (model.inc:1902-1904), the fiscal rule of e_govTr (:1840), the adaptive
    investment of e_primaryBalance (:1862), a forward-looking debt stock
    (e_DebtStk, :2101), a free tax rate whose rate row is not written (e_tImp,
    e_tExp, e_tFac, e_tPrd, e_tpsb, e_tPhn, :2580-2610), and a non-positive
    weight in e_avgDebtInt (its ``max(0, .)`` is written as the identity)."""
    inst = {e for (e,) in gdx_sets["inst"]}
    pairs = set(gdx_sets["mapinst"])
    if pairs != {(e, e) for e in inst}:
        raise NotImplementedError(
            f"mapInst is not the identity on inst ({sorted(pairs)[:3]}): the "
            "institution rows sum over it as one"
        )
    for name in ("p_markup", "p_chiFdRD"):
        if any(params.get(name.lower(), {}).values()):
            raise NotImplementedError(
                f"{name} is not empty: e_entrY's markups and R&D are not written"
            )
    resp = params.get("iffiscalresp", {}).get((), 0.0)
    if resp != 0:
        raise NotImplementedError(
            f"ifFiscalResp = {resp}: e_govTr's fiscal rule is not written"
        )
    if gdx_sets.get("map_adpinv"):
        raise NotImplementedError("map_adpInv is not empty: adaptive investment")
    if (BASE_YEAR,) in set(gdx_sets["tnext"]):
        raise NotImplementedError(
            f"{BASE_YEAR} is in tNext: e_DebtStk's forward-looking stock is not written"
        )
    base, fixed = _lower(data.base), _lower(data.fixed)
    # the cells each rate row reads: iImp, iExp, aact and flagXFac's (a, actFp)
    act_fp = {n for (n,) in gdx_sets["actfp"]}
    read = {
        "tImp": gdx_sets["iimp"],
        "tExp": gdx_sets["iexp"],
        "tFac": [(a, n) for n, a, _v in gdx_sets["flagxfac"] if n in act_fp],
        "tPrd": gdx_sets["aact"],
        "tpsb": gdx_sets["aact"],
        "tPhn": gdx_sets["aact"],
    }
    for name, keys in read.items():
        cells = fixed.get(name.lower(), {})
        free = sorted(k for k in keys if (*k, data.solve_year) not in cells)
        if free:
            raise NotImplementedError(
                f"{name}{free[0]} is free in {data.solve_year}: its rate row is not written"
            )
    rate = base.get("rdebtstk", {})
    for (i,) in gdx_sets["instfd"]:
        weight = (base.get("debtnew", {}).get((i,), 0.0) + 1e-10) * (
            1 - rate.get((i,), 0.0)
        )
        if weight <= 0:
            raise NotImplementedError(
                f"e_avgDebtInt({i}): weight {weight} <= 0, max(0, .) is not written"
            )


def _check_macro_rows(
    data: MANAGEData,
    params: Mapping[str, Cells],
    gdx_sets: Mapping[str, tuple[tuple[str, ...], ...]],
) -> None:
    """What ``ManageCapital``, ``ManageMacro`` and ``ManageDemography`` leave out
    must be off in the data: a capital account closure other than savfExoRel
    (e_savf's and e_rore's other branches, model.inc:1985-1997, 3148-3180),
    stock changes (``tdelst $ ifDelSt`` in e_inv and e_gdpmp, :2169, 3264), the
    forward-looking branches of e_rore and e_kstock (:1988, 3565), and the
    elasticity branch of e_ror (``epsRor.l(t0)`` not 0, :2047)."""
    closure = params.get("capaccclosure", {}).get((), 0.0)
    if closure != SAVF_EXO_REL:
        raise NotImplementedError(
            f"capAccClosure = {closure}: only savfExoRel ({SAVF_EXO_REL}) is written"
        )
    for flag in ("ifDelSt", "ifForwardLooking"):
        value = params.get(flag.lower(), {}).get((), 0.0)
        if value != 0:
            raise NotImplementedError(f"{flag} = {value}: only {flag} = 0 is written")
    eps = _lower(data.base).get("epsror", {}).get((), 0.0)
    if eps != 0:
        raise NotImplementedError(
            f"epsRoR.l(t0) = {eps}: e_ror's elasticity branch is not written"
        )
    if (BASE_YEAR,) in set(gdx_sets["tnext"]):
        raise NotImplementedError(
            f"{BASE_YEAR} is in tNext: e_kstock's forward-looking stock is not written"
        )


def _solve_year_fixed(
    data: MANAGEData,
    sets: Mapping[str, tuple[str, ...]],
    gdx_sets: Mapping[str, tuple[tuple[str, ...], ...]],
) -> dict[str, np.ndarray]:
    """``SOLVE_YEAR_FIXED`` as arrays at the first solved year (``advance_year``
    moves them to each later one). The rows read every cell of ``brateU`` and the
    ``drate`` of each age but the first (model.inc:2184-2196): each must be fixed
    in every solved year."""
    fixed = _lower(data.fixed)
    ages = [e for (e,) in gdx_sets["age"]]
    out: dict[str, np.ndarray] = {}
    for name, dom in SOLVE_YEAR_FIXED.items():
        cells = fixed.get(name.lower(), {})
        for year in data.years[1:]:
            read = {"brateU": [(year,)], "drate": [(a, year) for a in ages[1:]]}
            missing = [k for k in read[name] if k not in cells]
            if missing:
                raise ValueError(
                    f"{name}{missing[0]} is not fixed: the {year} rows read it "
                    "as a number"
                )
        out[name] = _array(cells, dom, sets, what=name, year=data.years[1])
    return out


def _rshr_gdp_gov_rows(
    values: Mapping[str, np.ndarray], sets: Mapping[str, tuple[str, ...]]
) -> np.ndarray:
    """1 on the rows of e_rshrGDPGov: ``(ginv(f) or gov(f))`` and ``xfd``,
    ``rshrGDP`` and ``nshrGDP`` free (``.range ne 0``, model.inc:3328)."""
    owners = sets["oa"]
    # gov is a subset of inst (INDICATORS) and of f: matched by name
    gov = {sets["inst"][k] for k in np.nonzero(values["gov"])[0]}
    ginv = {owners[k] for k in np.nonzero(values["ginv"])[0]}
    free = values["xfd_free"] * values["rshrGDP_free"] * values["nshrGDP_free"]
    out = np.zeros(len(owners))
    for k, f in enumerate(owners):
        if f in sets["f"] and f in gov | ginv and free[k] != 0:
            out[k] = 1.0
    return out


def _check_emission_rows(
    data: MANAGEData,
    params: Mapping[str, Cells],
    gdx_sets: Mapping[str, tuple[tuple[str, ...], ...]],
) -> None:
    """What ``ManageEmissions`` leaves out must be off in the data: land-use
    emissions (e_emiLUCF and its terms in e_emiSecA and e_emiInv, model.inc:3392,
    3404, 3417; their rows exist where ``p_rhoEmiLnd`` is not 0), an emission tax
    (``tEmi`` free or not 0) without an emission target (``ghg_target``), the
    carbon term of e_emiInv (:3418, for an inventory named "LUCF"; GHA's is
    "LULUCF"), and exogenous land cover change (``p_exolCovAreaChg``, :3470).
    e_emiTot's carbon term (:3433) is compiled out: ``considerCarbon`` is off
    (mac/gui_baseline_one_year.gms:83); a compile switch the GDX does not hold,
    so its run-time check is the shaken-point gap of e_emiTot against GAMS's
    own row (test_reporting.test_reporting_rows_are_gams_rows_off_every_solution)."""
    if any(params.get("p_rhoemilnd", {}).values()):
        raise NotImplementedError(
            "p_rhoEmiLnd is not empty: e_emiLUCF (land-use emissions) is not written"
        )
    taxed = sorted(
        k
        for k, v in _lower(data.fixed).get("temi", {}).items()
        if k[-1] == data.solve_year and v != 0
    )
    emitters = {(e, a) for e, a in gdx_sets["emiflag"]}
    fixed = {
        k[:-1] for k in _lower(data.fixed).get("temi", {}) if k[-1] == data.solve_year
    }
    free = sorted(emitters - fixed)
    if (taxed or free) and not data.ghg_path:
        raise NotImplementedError(
            f"tEmi is free or not 0 in {data.solve_year} ({(taxed + free)[:3]}): "
            "an emission tax comes with MANAGEData.ghg_target"
        )
    if any(g.lower() == "lucf" for (g,) in gdx_sets["ghginv"]):
        raise NotImplementedError(
            "ghgInv has LUCF: the carbon term of e_emiInv is not written"
        )
    if any(params.get("p_exolcovareachg", {}).values()):
        raise NotImplementedError(
            "p_exolCovAreaChg is not empty: e_lCovArea's exogenous change is not "
            "written"
        )


def _inventory_shares(
    params: Mapping[str, Cells], sets: Mapping[str, tuple[str, ...]]
) -> dict[str, np.ndarray]:
    """``p_ghgInvAlloc(ghgInv, em, src, a)`` as the three sums of e_emiInv read
    it (model.inc:3410-3416): ``src`` a good of emSrc (``emiComm``), a factor of
    actFp (``emiFact``) or the label "EmiXP" (``emiXP``)."""
    goods, factors = set(sets["emSrc"]), set(sets["actFp"])
    comm: dict[tuple[str, ...], float] = {}
    fact: dict[tuple[str, ...], float] = {}
    xp: dict[tuple[str, ...], float] = {}
    for (g, e, src, a), v in params.get("p_ghginvalloc", {}).items():
        if src in goods:
            comm[(g, e, src, a)] = v
        elif src in factors:
            fact[(g, e, src, a)] = v
        elif src.lower() == "emixp":
            xp[(g, e, a)] = v
        else:
            raise ValueError(
                f"p_ghgInvAlloc{(g, e, src, a)}: {src!r} is no good of emSrc, factor "
                "of actFp or EmiXP (e_emiInv's sums)"
            )
    return {
        "p_ghgInvAlloc_comm": _array(
            comm, ("ghgInv", "em", "emSrc", "aa"), sets, what="p_ghgInvAlloc"
        ),
        "p_ghgInvAlloc_fact": _array(
            fact, ("ghgInv", "em", "actFp", "a"), sets, what="p_ghgInvAlloc"
        ),
        "p_ghgInvAlloc_xp": _array(
            xp, ("ghgInv", "em", "a"), sets, what="p_ghgInvAlloc"
        ),
    }


def _free_cells(
    data: MANAGEData, name: str, sets: Mapping[str, tuple[str, ...]]
) -> np.ndarray:
    """1 where variable ``name`` is free in the solve year: every cell but those
    ``data.fixed`` holds at ``data.solve_year`` (``lo == up``)."""
    dom = domains_of(name)
    out = np.ones(tuple(len(sets[d]) for d in dom))
    cells = {
        k[:-1]: 0.0
        for k in _lower(data.fixed).get(name.lower(), {})
        if k[-1] == data.solve_year
    }
    # the keys keep the vintage, which _array drops
    fixed = _array(
        dict.fromkeys(cells, 1.0), VARIABLES[name], sets, what=name, strict=False
    )
    return out - fixed


def _vintages(
    data: MANAGEData,
    params: Mapping[str, Cells],
    gdx_sets: Mapping[str, tuple[tuple[str, ...], ...]],
    sets: Mapping[str, tuple[str, ...]],
    values: dict[str, Any],
    base: dict[str, Any],
) -> None:
    """What old and new capital add to ``values`` and ``base``.

    A run's ``p_alphaXfac`` of the old tree are the shares of its last year, where GAMS
    updated them (``fpParUpdate``: the nests whose two elasticities differ,
    Base.inc:939). Those of the base are computed from its levels as GAMS does."""
    for name, dom in VINTAGE_PARAMETERS.items():
        values[name] = _array(
            params.get(name.lower(), {}), dom, sets, what=name,
            strict=name not in NOT_STRICT,
        )  # fmt: skip
    nodes, parents = sets["fpNest"], sets["fpPar"]
    flag, sigma = values["flagXfac"] != 0, values["p_sigmaXFac"]
    moved = sigma != values["p_sigmaXFacNew"]
    alpha = values["p_alphaXfac"]
    additive = values["isAdditiveCes"] != 0
    if (moved & additive[:, None] & (alpha != 0).any(axis=0)).any():
        raise NotImplementedError(
            "an additive nest has two elasticities, one of each capital: the update "
            "of its shares is not written"
        )
    x, p = base["xfac"], base["pxfac"]
    for i, j, k in zip(*np.nonzero(alpha), strict=True):
        if moved[j, k]:
            q = nodes.index(parents[j])
            alpha[i, j, k] = x[i, k] / x[q, k] * (p[i, k] / p[q, k]) ** sigma[j, k]
    values["oldShares_moved"] = (moved & (alpha != 0).any(axis=0)).astype(float)
    (cap,) = [c for c, f in zip(nodes, values["cap"], strict=True) if f]
    active = np.array([a in {e for (e,) in gdx_sets["aact"]} for a in sets["a"]])
    bare = active & ~flag[nodes.index(cap)]
    if bare.any():
        raise NotImplementedError(
            f"{sets['a'][int(np.flatnonzero(bare)[0])]} uses no capital: e_xpOldNoCap "
            "(model.inc:3006) is not written"
        )
    uses_capital = flag[nodes.index(cap)].astype(float)
    values["rrat_free"] = values["rrat1_free"] = uses_capital
    values["oldCap_free"] = np.zeros_like(uses_capital)
    values["chixFacVNew_free"] = _free_cells(data, "chixFacVNew", sets)
    # GAMS solves no base year: its capital is all old, and both trees cost the same
    base["pxfacNew"] = base["pxfac"].copy()
    base["pxfacIndNew"] = base["pxfacInd"].copy()
    base["lambdaxfacNew"] = base["lambdaxfac"].copy()


def calibrate(data: MANAGEData) -> Calibration:
    """The arrays of the production, make matrix, trade and final demand
    groups, from GAMS's calibration."""
    gdx_sets, params = _lower(data.sets), _lower(data.params)
    _check_switches(params, gdx_sets)
    _check_year_free(params, data.years)
    sets = {s: tuple(e for (e,) in gdx_sets[s.lower()]) for s in SETS}
    # alias(inst, instp): a row over two institutions needs a second set name,
    # the Pyomo backend names an equation's index sets by domain. GAMS has no
    # ``instp`` set (it is a Python-only alias of ``inst`` that works around the
    # backend giving a repeated domain the first dimension's index set for both);
    # a consumer mapping ``cal.sets`` to GDX sets must skip it.
    sets["instp"] = sets["inst"]

    values: dict[str, Any] = {}
    for name, dom in PARAMETERS.items():
        values[name] = _array(
            params.get(name.lower(), {}),
            dom,
            sets,
            what=name,
            year=BASE_YEAR,
            strict=name not in NOT_STRICT,
        )
    for name, dom in INDICATORS.items():
        cells = dict.fromkeys(gdx_sets[name.lower()], 1.0)
        values[name] = _array(cells, dom, sets, what=name)
    # sam(i,a), the condition of e_xap (model.inc:1379)
    sam_ia = {
        key: v
        for key, v in params["sam"].items()
        if key[0] in sets["i"] and key[1] in sets["a"]
    }
    values["sam"] = _array(sam_ia, ("i", "a"), sets, what="sam")
    _check_tree_rows(values, sets, gdx_sets)
    values["lambdaxfac_free"] = _lambda_free(data, sets, gdx_sets)
    _check_trade_rows(values, sets)
    values["sam_aa"] = _agent_cells(params, sets, values)
    values["tPaf_free"] = _rate_free(data, values["sam_aa"], sets)
    # D. final demand: xaact over the final demanders (model.inc:2335), sam(i,h)
    # (the sum of e_pfh, :2261), bh and eh (fixed variables)
    values["xaact"] = _array(
        dict.fromkeys(gdx_sets["xaact"], 1.0), ("i", "oa"), sets, what="xaact",
        strict=False,
    )  # fmt: skip
    sam_ih = {
        key: 1.0
        for key, v in params["sam"].items()
        if v != 0 and key[0] in sets["i"] and key[1] in sets["h"]
    }
    values["sam_h"] = _array(sam_ih, ("i", "h"), sets, what="sam")
    _check_energy_shifter(data)
    _check_demand_rows(values, sets, gdx_sets)
    values |= _fixed_parameters(data, sets)
    # I. factor markets: the tree's nests, its cells outside actFmp dropped
    _check_factor_rows(params, gdx_sets, data.base)
    for name, dom in (
        ("fmNestFmp", ("fmAll", "actFmp")),
        ("fmNesting", ("fmAll", "fmAll", "actFmp")),
    ):
        cells = dict.fromkeys(gdx_sets[name.lower()], 1.0)
        values[name] = _array(cells, dom, sets, what=name, strict=False)

    # E-G. institutions, government, funds and debt
    _check_institution_rows(data, params, gdx_sets)
    for name, dom in SOLVE_YEAR_PARAMETERS.items():
        values[name] = _array(
            params.get(name.lower(), {}), dom, sets, what=name, year=data.solve_year
        )
    sam_inst = {
        key: 1.0
        for key, v in params["sam"].items()
        if v != 0 and key[0] in sets["inst"] and key[1] in sets["inst"]
    }
    values["sam_inst"] = _array(sam_inst, ("inst", "inst"), sets, what="sam")
    for name in INSTITUTION_VARIABLES:
        values[f"{name}_free"] = _free_cells(data, name, sets)

    # H-K. capital, macro closure, demography
    _check_macro_rows(data, params, gdx_sets)
    values |= _solve_year_fixed(data, sets, gdx_sets)
    for name in (*MACRO_GROUP_VARIABLES, "rshrGDP", "nshrGDP"):
        values[f"{name}_free"] = _free_cells(data, name, sets)
    values["rshrGDPGov_rows"] = _rshr_gdp_gov_rows(values, sets)
    for name in (*INSTRUMENT_VARIABLES, *EMISSION_TAX_VARIABLES):
        values[f"{name}_free"] = _free_cells(data, name, sets)

    # L-M. emissions, land cover, reporting
    _check_emission_rows(data, params, gdx_sets)
    values |= _inventory_shares(params, sets)
    # hasEmit (iterloop.inc:64): the emission tax is in the prices and the revenue
    values["hasEmit"] = np.array(1.0 if data.ghg_path else 0.0)
    for name in REPORTING_VARIABLES:
        if name not in ("rshrGDP", "nshrGDP"):  # above, with the macro group's
            values[f"{name}_free"] = _free_cells(data, name, sets)

    base = to_arrays(data.base, sets)
    values["ifVint"] = np.array(1.0 if data.vintages else 0.0)
    if data.vintages:
        _vintages(data, params, gdx_sets, sets, values, base)
    t0 = {"xfac_t0": base["xfac"], "xp_t0": base["xp"], "p_t0": base["p"]}
    # the 2014 levels the factor rows read (model.inc:2751-2883: xfmSup.l(t0)...)
    t0 |= {f"{v}_t0": base[v] for v in ("xfmSup", "pfmSup", "pfmSupD")}
    # ... and the funds rows (model.inc:1961-1982, 2070: interest.l(t0)...)
    t0 |= {f"{v}_t0": base[v] for v in ("interest", "rore", "rgdpmp")}
    # ... and the capital and macro rows (model.inc:2047, 2904, 3238, 3253, 3330)
    t0 |= {
        f"{v}_t0": base[v]
        for v in ("kaps", "atFmSup", "ror", "trent", "er", "pwe", "pwm", "xfd")
    }
    # ... and the land cover and reporting rows (model.inc:3291, 3438-3490)
    t0 |= {f"{v}_t0": base[v] for v in ("lCovArea", "pop", "pxfac")}
    lag = {f"{v}_lag": base[v] for v in LAGGED}
    if data.vintages:
        lag["xfacNew_lag"] = base["xfacNew"]
    # the debt issued before last year: none at the first solve (blocks/funds.py)
    lag |= {name: np.zeros(len(sets["inst"])) for name in DEBT_HISTORY}
    return Calibration(sets=sets, values=values, base=base, lag=lag, t0=t0)
