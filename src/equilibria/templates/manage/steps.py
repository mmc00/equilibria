"""MANAGE's year steps (design, "Periods and recipe"; ADR-0011).

Blocks do not know periods (ADR-0006): what moves from one year to the next is
a step. ``advance_year`` moves the exogenous cells and the lags to the new
year; ``start_from_last_year`` builds the start point of the free cells as
GAMS's ``inc/solve/resLastYear.inc`` does, its quirks included (ADR-0008).

A fixed cell is ``lb == ub == level`` (``blocks/_cells.py``): moving it sets
the value and both bounds. Every number here is in solve units, read from
``ctx.template.data()`` (``GHA_BaU.gdx``); nothing is read from the solve year's
free levels, which are what the solve must find.

The years follow one another (2014, 2015, 2016...): a gap raises, since every rule
is a one-year change.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

from equilibria.core.recipe import Solver, StepContext
from equilibria.templates.manage.blocks.funds import debt_weight
from equilibria.templates.manage.calibration import DEBT_HISTORY, SOLVE_YEAR_FIXED
from equilibria.templates.manage.data import GHGS

Cells = dict[tuple, float]


def _param(data: Any, name: str) -> dict[tuple[str, ...], float]:
    """A GDX parameter, its name and labels matched case-insensitively (GAMS
    labels are; the GDX keeps the first spelling, ``pTotl``)."""
    cells = next((v for k, v in data.params.items() if k.lower() == name.lower()), None)
    if cells is None:
        raise KeyError(f"parameter {name!r} is not in the GDX")
    return {tuple(e.lower() for e in k): v for k, v in cells.items()}


def members(data: Any, name: str) -> frozenset[str]:
    cells = next((v for k, v in data.sets.items() if k.lower() == name.lower()), None)
    if cells is None:
        raise KeyError(f"set {name!r} is not in the GDX")
    return frozenset(k[0] for k in cells)


def _years(ctx: StepContext) -> tuple[str, str]:
    if ctx.prior is None:
        raise ValueError(f"period {ctx.period.name}: no year before it")
    if int(ctx.period.name) != int(ctx.prior.name) + 1:
        raise ValueError(
            f"{ctx.period.name} does not follow {ctx.prior.name}: MANAGE solves "
            "every year in between"
        )
    return ctx.period.name, ctx.prior.name


def _past(ctx: StepContext) -> list[str]:
    """The periods before ``ctx.period``, the latest first."""
    out, period = [], ctx.prior
    while period is not None:
        out.append(period.name)
        period = ctx.recipe.prior(period)
    return out


def _debt_history(ctx: StepContext) -> dict[str, dict[tuple, float]]:
    """``DEBT_HISTORY`` at ``ctx.period``: the terms of e_avgDebtInt (model.inc:
    2135-2143) of the debt issued two years ago or earlier."""
    m, years = ctx.model, _past(ctx)
    weight = dict.fromkeys(m.var_cells("debtNew", ctx.period.name), 0.0)
    interest = dict(weight)
    for age, year in enumerate(years[1:], start=2):
        new, repaid = m.values("debtNew", year), m.values("rDebtStk", year)
        rate, premium = m.value("interest", (), year), m.values("riskPrem", year)
        for k in weight:
            w = debt_weight(new[k], repaid[k], age)
            weight[k] += w
            interest[k] += w * rate * premium[k]
    return dict(zip(DEBT_HISTORY, (weight, interest), strict=True))


def move_fixed(m: Any, name: str, period: str, levels: Mapping[tuple, float]) -> None:
    m.set_bounds(name, period, {k: (v, v) for k, v in levels.items()})
    m.fix_cells(name, period, dict(levels))


def own_levels(data: Any) -> frozenset[str]:
    """The fixed variables that take the data's level of each year, not last year's:
    a shock to one of them would last one year only."""
    names = set(SOLVE_YEAR_FIXED)
    if data.gdp_free:
        names.add("chixFacL")
    if data.projection is not None and data.projection.depreciation:
        names.add("deprA")
    return frozenset(names)


# ── advance_year: the exogenous cells and the lags ───────────────────────────


def advance_year(ctx: StepContext) -> None:
    """Fix the exogenous cells of ``ctx.period`` by the design's rules, and the
    lags ``<var>_lag`` at the prior period's level of ``<var>``. Run after
    ``freeze_other_periods``. No-op for the first period.

    The rules (``iterloop.inc``), every other fixed cell at last year's level
    (world prices, tax rates, instruments, ``savfGDP`` :651-652, ``er`` :385):

    - ``rgdpmp = p_GDP(t)``, the GDP target (:470);
    - ``brateU`` and ``drate`` (``SOLVE_YEAR_FIXED``) at their own level of the
      year, which GAMS sets for every year before the first solve;
    - ``chixFacL``, when GDP is free (``MANAGEData.simulation``), at the
      baseline's level of the year;
    - ``deprA``, with your own depreciation by year (``projection.project``), at the
      rate of the year;
    - the debt history of ``e_avgDebtInt`` (``_debt_history``);
    - ``atFmSup`` of the labour factors grows with ``p_popT("P1564")`` (:490);
    - ``rowtransfers`` grows with ``pop.l("PTOTL") = p_popT`` (:165, 171;
      ``ifRowTransfersPop``), or with ``p_GDP`` (:172).
    """
    if ctx.prior is None:
        return
    m = ctx.model
    t, prior = _years(ctx)
    data = ctx.template.data()
    if t not in data.years:
        raise ValueError(
            f"{t} is not a year of the data ({data.years[0]}-{data.years[-1]})"
        )
    if data.gdp_free and t not in data.productivity:
        raise ValueError(
            f"{t}: the baseline of these projections goes to {max(data.productivity)}; "
            f"run it with manage_years({t})"
        )
    gdp, pop = _param(data, "p_GDP"), _param(data, "p_popT")
    labour = members(data, "l")
    by_pop = _param(data, "ifRowTransfersPop")[()] != 0
    tl, pl = t.lower(), prior.lower()
    growth = {
        "labour": pop[("p1564", tl)] / pop[("p1564", pl)],
        "transfers": (
            pop[("ptotl", tl)] / pop[("ptotl", pl)]
            if by_pop
            else gdp[(tl,)] / gdp[(pl,)]
        ),
    }

    def level(name: str, key: tuple, last: float) -> float:
        if name == "rgdpmp":
            return gdp[(tl,)]
        if name == "emiGHG" and key == (GHGS,):  # held only by a target
            return data.ghg_path[t]
        if name == "atFmSup" and key[0] in labour:
            return last * growth["labour"]
        if name == "rowtransfers":
            return last * growth["transfers"]
        return last

    own = {k.lower(): v for k, v in data.fixed_in(t).items()}
    yearly = own_levels(data)
    history = _debt_history(ctx)
    names = set(m.var_names())
    for name in sorted(names):
        held = m.fixed_cells(name, t)
        if not held:
            continue
        if name in history:
            move_fixed(m, name, t, {k: history[name][k] for k in held})
            continue
        if name in yearly:
            levels = own[name.lower()]
            last = m.values(name, prior)
            move_fixed(m, name, t, {k: levels.get(k, last[k]) for k in held})
            continue
        if name.endswith("_lag"):
            source = m.values(name.removesuffix("_lag"), prior)
            move_fixed(m, name, t, {k: source[k] for k in held})
            continue
        last = m.values(name, prior)
        move_fixed(m, name, t, {k: level(name, k, last[k]) for k in held})
    if data.vintages:
        _move_vintages(ctx, t, prior)


def _move_vintages(ctx: StepContext, t: str, prior: str) -> None:
    """The capital each activity starts the year with, last year's less depreciation
    (iterloop.inc:678), and from the second solved year on the shares of the old tree,
    that would buy what both trees bought last year at their average price
    (iterloop.inc:215-255): ``alphaUpdate`` is that share over the base year's."""
    m, cal = ctx.model, ctx.template.calibration()
    (cap,) = members(ctx.template.data(), "cap")
    old, new = m.values("xfac", prior), m.values("xfacNew", prior)
    lost = m.values("deprA", t)
    idle = m.fixed_cells("rrat", t)

    def kept(k: tuple[str, ...]) -> float:
        used = old[(cap, *k)] + new[(cap, *k)]
        return 0.0 if k in idle else max(1e-12, used) * (1 - lost[k])

    held = m.fixed_cells("oldCap", t)
    move_fixed(m, "oldCap", t, {k: kept(k) for k in held})
    # cells with no row are 0 after the base year: the use of old capital where there
    # is none, and the rent by activity, which is pxfac_preTax of each capital
    acts = cal.sets["a"]
    for name in ("rrat", "rrat1"):
        move_fixed(m, name, t, dict.fromkeys(m.fixed_cells(name, t), 0.0))
    by_activity = [
        k for k in m.fixed_cells("pfmSup", t) if k[0] in acts and k[1] == cap
    ]
    move_fixed(m, "pfmSup", t, dict.fromkeys(by_activity, 0.0))
    if len(_past(ctx)) < 2:
        return
    nodes, parents = cal.sets["fpNest"], cal.sets["fpPar"]
    alpha, sigma = cal.values["p_alphaXfac"], cal.values["p_sigmaXFac"]
    top = cal.values["fpTop"]
    p_old, p_new = m.values("pxfac", prior), m.values("pxfacNew", prior)
    shift = m.values("lambdaxfac", prior)

    def both(n: str, a: str) -> tuple[float, float]:
        """What the two trees bought of a node last year, and its average price."""
        x = [max(1e-14, old[n, a]), max(1e-14, new[n, a])]
        return sum(x), (p_old[n, a] * x[0] + p_new[n, a] * x[1]) / sum(x)

    levels = dict(m.values("alphaUpdate", prior))
    moved = cal.values["oldShares_moved"]
    for i, j, k in zip(*(alpha * moved).nonzero(), strict=True):
        child, parent, a = nodes[i], parents[j], acts[k]
        x, p = both(child, a)
        x_up, p_up = both(parent, a)
        own = shift[child, a] * (shift[parent, a] if top[j] else 1.0)
        s = sigma[j, k]
        share = max(1e-10, x / x_up * own ** (1 - s) * (p / p_up) ** s)
        levels[child, a] = share / alpha[i, j, k]
    move_fixed(m, "alphaUpdate", t, levels)


def positive_rate(solver: Solver) -> Solver:
    """``solver``, solving again from ``-interest`` when it ends at a negative
    interest rate. ``e_FundG`` and ``e_FundPriceD`` read ``interest**4``
    (``p_omegaFund``), so with no public borrowing the rows hold at both signs,
    and from a negative rate the next year has no solution. GAMS sets no bound
    (kill_equ.inc:39) and ends on the positive side. A bound here would change
    IPOPT's path in every other solve."""

    def solve(model: Any) -> str:
        status = solver(model)
        if status != "optimal":
            return status
        negative = {
            t: rate
            for t in model.periods
            if (rate := model.value("interest", (), t)) < 0
        }
        if not negative:
            return status
        for t, rate in negative.items():
            model.set_values("interest", t, {(): -rate})
        status = solver(model)
        if status == "optimal" and any(
            model.value("interest", (), t) < 0 for t in negative
        ):
            return "negative interest rate"
        return status

    return solve


# ── start_from_last_year: resLastYear.inc ───────────────────────────────────

# resLastYear.inc's rules, by the factor last year's level is multiplied by:
# 1 (a copy), the volume factor p_updateFac("","") (its rgovBalance reads
# p_updateFac(""," "), the same label), the value factor "v" or the price
# factor "p" (resLastYear.inc:42-406; a family's last assignment counts).
FLAT = frozenset(
    {
        "xfac", "pxfac", "pxfacInd", "pxfac_preTax", "lambdaxfac", "yieldLnd",  # :42-50
        "xfacNew", "pxfacNew", "pxfacIndNew", "lambdaxfacNew", "rrat", "rrat1",  # :192
        "px", "pp", "p", "ps", "ElecMix", "corrFac", "aps", "chims", "grK",  # :60-82
        "botGDP", "savfGDP", "trentAvg", "walras", "er",  # :98-113
        "debtGDP", "rDebtStk", "rDebtStkT",  # :131-138
        "xfmSup", "pfmSup", "pfmSupD",  # :142-145
        "xakShr", "cdeInt", "consScale",  # :150-159
        "pe", "pwe", "pwm", "trent",  # :184-194
        "rorc", "kstock", "kstocke", "depr", "deprA", "deprate",  # :200-209 (rorc: its copy at :200)
        "pexp", "pimp", "lambdaOa",  # :256-281
        "chixFacF", "chixFacA", "chixFacV", "chixFacFA", "chixFacL", "chixFacK",
        "chixFacKL", "chixFacFP", "chixFacNRG", "chixFacAgr",  # :285-294
        "tFac", "tPrd", "tpsb", "tPhn", "tExp", "tImp", "tVat", "tVat0", "tVatD0",
        "tVatD1", "tVatD2", "tVatM0", "tVatM1", "tVatM2", "tPIT", "tPIT0", "tPITD0",
        "tPITD1", "tPITM0", "tPITM1", "tCIT", "tCIT0", "tCITD0", "tCITD1", "tCITM0",
        "tCITM1", "tDr", "tmAll", "tPafD0", "tPafD2", "tPafM0", "tPafM2",  # :298-398
        "SectShr", "nrgInt", "emiInt", "chiEmi", "chiEmiFac",  # :114-233, 435
        "lCovArea", "elyInt", "pgdpfc", "rshrGDP", "GdpCompShr",  # :239-276
        # :240 copies dCarbon, and :470 sets it to carbCnt times the change of
        # lCovArea since t0, which :239 copied flat: 0, its 2014 level (none)
        "dCarbon",
        "tEmi", "rtEmi", "tEmiD0",  # :357-360
    }
)  # fmt: skip
VOLUME = frozenset(
    {
        "xp", "x", "xs", "delst", "mdelst", "facty", "kapy",  # :62-73
        "rgovBalance", "xfd",  # :91, 103
        "debtStk", "debtStkT", "debtPay", "debtInterest", "debtPrincipal",
        "debtNew", "debtNewT",  # :129-136
        "xak", "unemp", "xa", "xat", "xd", "xe", "xm", "kaps",  # :149-197
        "totExp", "rTotExp", "totimp", "rtotimp", "rgdpmp",  # :254-263
        "emiComm", "emiFact", "emiXP", "emiSecA", "emiTot", "emiGHG", "emiInv",  # :218-226
        "gdpfc", "rgdpfc", "SectTot",  # :269-270, 434
    }
)  # fmt: skip
VALUE = frozenset(
    {
        "yh", "yhDsp", "yg", "ygov", "gtax", "dgovtax", "govBalance",
        "primaryBalance", "fiscalBalance", "entrY", "savEntr", "savf", "bot",
        "transfers", "rowtransfers", "yf",  # :75-102
        "savh", "FundT", "FundG", "FundP", "FundF", "totTr",  # :120-128
        "prodInv", "gdpmp", "ygPit", "ygCit", "ygTot",  # :201, 262, 402-406
        "ygEmi", "ygEmiXP",  # :404-405
    }
)  # fmt: skip
PRICE = frozenset(
    {
        "pf", "pmarg", "cpi", "pindh", "FundPrice", "FundPriceD", "pxak", "pa",
        "paf", "pd", "pda", "pma", "pgdpmp",  # :104-261
    }
)  # fmt: skip
# max(floor, last year's level) (rore :79, ror :198, interest :127)
FLOORED = {"rore": 1e-10, "ror": 1e-10, "interest": 1e-7}
# Not in resLastYear.inc: the level inical.inc gave every year over ttCal,
# which is the 2014 level (atFmSup :1195, avgDebtInt :227-228).
CALIBRATED = frozenset({"atFmSup", "avgDebtInt"})
# resLastYear.inc copies these on the exported goods only (iExp): the goods
# GHA neither produces nor exports start at 0 (tPaf :393, chiP :433 copied
# flat, ygPaf :401 as a value). Upstream quirk, kept (ADR-0008).
EXPORTED_ONLY = {"tPaf": "flat", "tPaf0": "flat", "tPafD1": "flat",
                 "tPafM1": "flat", "chiP": "flat", "ygPaf": "value"}  # fmt: skip
# tPaf, tPaf0 and the goods-first families are indexed (i, ...); chiP (a, i)
GOOD_AT = {"chiP": 1}
# resLastYear.inc:275 copies nshrGDP over f (gov, inv, ginv) only: the
# household's share starts at 0 (design, the upstream quirks; ADR-0008)
OVER_F = frozenset({"nshrGDP"})
# not in resLastYear.inc: the level before it, GAMS's default 0 (no record)
NOT_IN_FILE = frozenset({"dummy"})
# The sets resLastYear.inc writes a family over (its first index, :60-189): a
# cell outside them keeps the level it had before the file ran. Inside the
# rows' domains this changes nothing; it matters for the cells GAMS leaves free
# and no row reads (a good GHA neither produces nor trades), which GAMS reports
# at that level.
OVER = {
    "px": "aact", "pp": "aact", "xp": "aact",  # :60-62
    "ps": "iAct", "xs": "iAct",  # :65-67
    "pd": "iDom", "pda": "iDom", "xd": "iDom",  # :181-183
    "pe": "iExp", "pwe": "iExp", "xe": "iExp",  # :184-186
    "pma": "iImp", "pwm": "iImp", "xm": "iImp",  # :187-189
    "pa": "iArm", "xat": "iArm", "pmarg": "iArm",  # :117, 175-176
}  # fmt: skip


def start_from_last_year(ctx: StepContext) -> None:
    """Set the start of every free cell of ``ctx.period`` as ``resLastYear.inc``
    does, from last year's levels: a copy, or the volume, value or price factor
    (``p_updateFac``, :20-29), the per-capita and population rules, and the
    level before the file for a cell it does not set (the exported-goods
    quirks). No-op for the first period. Run after ``advance_year``."""
    _res_last_year(ctx, solved=True)


def unread_from_last_year(ctx: StepContext) -> None:
    """``resLastYear.inc`` on the cells GAMS leaves free and no row reads (the
    template fixes them: no column). The solve never moves them, so GHA_BaU.gdx
    reports them at this level: ``totTr(w-ww_world)`` grown as a value
    (:128), the supply price of the energy goods GHA does not produce at its
    level before the file (iniEmis.inc:640, ``ps`` is written on iAct only,
    :67), the prices of the goods it does not trade at 0. They stay fixed,
    value and both bounds. No-op for the first period."""
    _res_last_year(ctx, solved=False)


def start_emission_tax(ctx: StepContext) -> None:
    """The start of the emission tax where last year's level gives 0, as in the first
    year of an emission target (``inc/shockFiles/redGhg.inc``): the shifter
    ``tEmiD0`` at 0.01, and the rates and revenues at what their rows give with it.
    No-op without a target. Run last."""
    data = ctx.template.data()
    if ctx.prior is None or not data.ghg_path:
        return
    m, t = ctx.model, ctx.period.name

    def fill(name: str, level: Callable[[tuple], float]) -> dict[tuple, float]:
        held, now = m.fixed_cells(name, t), m.values(name, t)
        new = {k: level(k) for k, v in now.items() if v == 0 and k not in held}
        m.set_values(name, t, new)
        return {**now, **new}

    shift = fill("tEmiD0", lambda _k: 0.01)[()]
    v = {
        n: m.values(n, t)
        for n in (
            "tEmi0", "tEmiD1", "tEmiD2", "tEmiM0", "tEmiM1", "tEmiM2", "chiEmi",
            "chiEmiXP", "xa", "xp",
        )
    }  # fmt: skip
    cal, scale = ctx.template.calibration(), m.value("emical", (), t)

    def table(name: str, *domains: str) -> dict[tuple[str, ...], float]:
        arr = cal.values[name]
        return {
            tuple(cal.sets[d][i] for d, i in zip(domains, pos, strict=True)): float(
                arr[pos]
            )
            for pos in zip(*arr.nonzero(), strict=True)
        }

    greenhouse = {e for e, p in table("p_emiConv", "em", "polltype") if p == GHGS}

    def rate(k: tuple) -> float:
        e, a = k
        added = v["tEmi0"][k] + v["tEmiD1"][(e,)] + v["tEmiD2"][(a,)]
        added += shift if e in greenhouse else 0.0
        return added * v["tEmiM0"][()] * v["tEmiM1"][(e,)] * v["tEmiM2"][(a,)]

    tax = fill("tEmi", rate)
    price = m.value("pgdpmp", (), t)
    fill("rtEmi", lambda k: tax[k] / price)
    goods: dict[tuple, float] = {}
    for (e, s, a), w in table("p_rhoEmi", "em", "emSrc", "aa").items():
        paid = tax[e, a] * scale * v["chiEmi"][e, s, a] * w * v["xa"][s, a]
        goods[(a,)] = goods.get((a,), 0.0) + paid
    # redGhg.inc starts it at the tax on output, without the one on factors
    output: dict[tuple, float] = {}
    for (e, a), w in table("p_rhoEmiXP", "em", "a").items():
        paid = tax[e, a] * v["chiEmiXP"][e, a] * w * v["xp"][(a,)]
        output[(a,)] = output.get((a,), 0.0) + paid
    bought = fill("ygEmi", lambda k: goods.get(k, 0.0))
    made = fill("ygEmiXP", lambda k: output.get(k, 0.0))
    total = {("Emi",): sum(bought.values()), ("EmiXP",): sum(made.values())}
    fill("yg", lambda k: total.get(k, 0.0))


def _res_last_year(ctx: StepContext, *, solved: bool) -> None:
    if ctx.prior is None:
        return
    t, prior = _years(ctx)
    m = ctx.model
    data = ctx.template.data()
    gdp, pop = _param(data, "p_GDP"), _param(data, "p_popT")
    pop_age = _param(data, "p_popAge0")
    exported = members(data, "iExp")
    demanders = members(data, "f")
    over = {name: members(data, sets) for name, sets in OVER.items()}
    # the level a cell has before resLastYear.inc runs: inical.inc sets the
    # base year only, so 0, but for the supply price of an energy good (mtoe
    # in its SAM row): iniEmis.inc:640 sets ps over ttCal (both years) to the
    # energy price, which inical.inc:1602 keeps as p_chiPS before :1603 resets
    # the base year to 1
    sam, mtoe = _param(data, "sam"), _param(data, "mtoe")
    # GAMS: sum(is $ sam(i,is), mtoe(i,is)) != 0, per good
    mtoe_sum: dict[str, float] = {}
    for (i, j), v in mtoe.items():
        if sam.get((i, j), 0.0) != 0:
            mtoe_sum[i] = mtoe_sum.get(i, 0.0) + v
    energy = {i for i, v in mtoe_sum.items() if v != 0}
    chi_ps = _param(data, "p_chiPS")

    def before(name: str, key: tuple) -> float:
        if name == "ps" and key[0].lower() in energy:
            return chi_ps[(key[0].lower(),)]
        return 0.0

    tl, pl = t.lower(), prior.lower()
    # resLastYear.inc:20-29: the volume factor is GDP growth, at least
    # 1 - depr + 0.01 in the first year after the base (depr of the solve year
    # before the solve: its calibrated level, last year's); "p" is last year's
    # growth of pgdpmp, 1 with no year before last, and per point of real growth
    # when GDP grew in both years; "v" = volume x price
    gdp_growth = gdp[(tl,)] / gdp[(pl,)]
    pop_growth = pop[("ptotl", tl)] / pop[("ptotl", pl)]
    past = _past(ctx)
    if data.gdp_free and len(past) > 1:
        # iterloop.inc:182, the task Simulation: the baseline's growth, plus what
        # last year's growth per head differed from the baseline's
        per_head = (m.value("rgdpmp", (), prior) / m.value("rgdpmp", (), past[1])) / (
            pop[("ptotl", pl)] / pop[("ptotl", past[1].lower())]
        )
        planned = _param(data, "p_ggdppcT")[(pl,)]
        gdp_growth += pop_growth * (per_head - 1 - planned)
    volume, price = gdp_growth, 1.0
    if len(past) == 1:
        volume = max(1 - m.value("depr", (), prior) + 0.01, gdp_growth)
    else:
        price = m.value("pgdpmp", (), prior) / m.value("pgdpmp", (), past[1])
        last_growth = m.value("rgdpmp", (), prior) / m.value("rgdpmp", (), past[1])
        # :28 reads rgdpmp.l(t) before iterloop.inc:470 fixes it: :24 left it free
        if last_growth > 1 and gdp_growth > 1:
            price = price / last_growth * gdp_growth
    value = volume * price
    factor = {"flat": 1.0, "volume": volume, "value": value, "price": price}

    def rule(name: str) -> Callable[[tuple, float], float]:
        if name in FLAT:
            return lambda _k, x: x
        if name in VOLUME:
            return lambda _k, x: x * volume
        if name in VALUE:
            return lambda _k, x: x * value
        if name in PRICE:
            return lambda _k, x: x * price
        if name in FLOORED:
            floor = FLOORED[name]
            return lambda _k, x: max(floor, x)
        if name in CALIBRATED:
            first = m.values(name, past[-1])
            return lambda k, _x: first[k]
        if name in EXPORTED_ONLY:
            f, at = factor[EXPORTED_ONLY[name]], GOOD_AT.get(name, 0)
            return lambda k, x: x * f if k[at] in exported else 0.0
        if name in ("uh", "mmuh", "rgdppc"):  # :160-161, 265, per capita
            return lambda _k, x: x * gdp_growth / pop_growth
        if name == "ggdppc":  # :266, rgdppc.l(t)/rgdppc.l(t-1) - 1 after :265
            return lambda _k, _x: gdp_growth / pop_growth - 1
        if name in OVER_F:
            return lambda k, x: x if k[0] in demanders else 0.0
        if name in NOT_IN_FILE:
            return lambda _k, _x: 0.0
        if name == "hpop":  # :212
            return lambda _k, x: x * pop_growth
        if name == "pop":  # iterloop.inc:165, before resLastYear: UN population
            return lambda k, _x: pop[(k[0].lower(), tl)]
        if name == "popAge":  # inical.inc:1224 over ttCal; resLastYear: none
            return lambda k, _x: pop_age[(tl, k[0].lower())]
        raise NotImplementedError(
            f"start_from_last_year: {name} has a free cell and no rule of "
            "resLastYear.inc is written for it"
        )

    # GAMS's free cells: the model's (solved), or those the template fixed
    # because no row reads them (GAMS leaves them free, so the file sets them
    # too; they stay fixed here, value and bounds)
    unread: dict[str, list[tuple]] = {}
    if not solved:
        for name, key in cast("Any", m).manage_unread:
            unread.setdefault(name, []).append(key)
    for name in m.var_names():
        if name.endswith("_lag"):
            continue
        held = m.fixed_cells(name, t)
        free = [k for k in m.var_cells(name, t) if k not in held] if solved else []
        pinned = unread.get(name, [])
        if not free and not pinned:
            continue
        last = m.values(name, prior)
        try:
            f = rule(name)
        except NotImplementedError:
            if free:
                raise
            # a family the file does not write keeps its level before it: the
            # unread cells of chiEmiXP, tEmi, xfmSupUpdateFac... (0: no record)
            f = lambda k, _x, name=name: before(name, k)  # noqa: E731
        inside = over.get(name)

        def start(k: tuple, f=f, last=last, inside=inside, name=name) -> float:
            if inside is not None and k[0] not in inside:
                return before(name, k)
            return f(k, last[k])

        m.set_values(name, t, {k: start(k) for k in free})
        if pinned:
            move_fixed(m, name, t, {k: start(k) for k in pinned})
    if solved and data.vintages and len(past) == 1:
        # resLastYear.inc:437-452, the first year: the old tree shrinks with the
        # capital left, and the new one makes the rest of last year's output, grown
        lost, last = m.values("deprA", t), m.values("xfac", prior)
        kept = {k: x * (1 - lost[(k[1],)]) for k, x in last.items()}
        m.set_values("xfac", t, {k: max(1e-16, v) for k, v in kept.items() if last[k]})
        m.set_values(
            "xfacNew",
            t,
            {k: max(1e-16, x * volume - kept[k]) for k, x in last.items() if x},
        )
