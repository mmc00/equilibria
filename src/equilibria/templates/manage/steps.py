"""MANAGE's year steps (design, "Periods and recipe"; ADR-0011).

Blocks do not know periods (ADR-0006): what moves from one year to the next is
a step. ``advance_year`` moves the exogenous cells and the lags to the new
year; ``start_from_last_year`` builds the start point of the free cells as
GAMS's ``inc/solve/resLastYear.inc`` does, its quirks included (ADR-0008).

A fixed cell is ``lb == ub == level`` (``blocks/_cells.py``): moving it sets
the value and both bounds. Every number here is in solve units, read from
``ctx.template.data()`` (``GHA_BaU.gdx``); nothing is read from the solve year's
free levels, which are what the solve must find.

One year only: ``p_updateFac("","p")`` is 1 when there is no year before last
(``resLastYear.inc:25-27``); a recipe with a third year raises.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from equilibria.core.recipe import StepContext

Cells = dict[tuple, float]


def _param(data: Any, name: str) -> dict[tuple[str, ...], float]:
    """A GDX parameter, its name and labels matched case-insensitively (GAMS
    labels are; the GDX keeps the first spelling, ``pTotl``)."""
    cells = next(v for k, v in data.params.items() if k.lower() == name.lower())
    return {tuple(e.lower() for e in k): v for k, v in cells.items()}


def _members(data: Any, name: str) -> frozenset[str]:
    cells = next(v for k, v in data.sets.items() if k.lower() == name.lower())
    return frozenset(k[0] for k in cells)


def _years(ctx: StepContext) -> tuple[str, str]:
    if ctx.prior is None:
        raise ValueError(f"period {ctx.period.name}: no year before it")
    if ctx.recipe.prior(ctx.prior) is not None:
        raise NotImplementedError(
            "a third year: p_updateFac('','p') from pgdpmp (resLastYear.inc:25-27) "
            "is not written"
        )
    return ctx.period.name, ctx.prior.name


def _move_fixed(m: Any, name: str, period: str, levels: Mapping[tuple, float]) -> None:
    m.set_bounds(name, period, {k: (v, v) for k, v in levels.items()})
    m.fix_cells(name, period, dict(levels))


# ── advance_year: the exogenous cells and the lags ───────────────────────────


def advance_year(ctx: StepContext) -> None:
    """Fix the exogenous cells of ``ctx.period`` by the design's rules, and the
    lags ``<var>_lag`` at the prior period's level of ``<var>``. Run after
    ``freeze_other_periods``. No-op for the first period.

    The rules (``iterloop.inc``), every other fixed cell at last year's level
    (world prices, tax rates, instruments, ``savfGDP`` :651-652, ``er`` :385):

    - ``rgdpmp = p_GDP(t)``, the GDP target (:470);
    - ``atFmSup`` of the labour factors grows with ``p_popT("P1564")`` (:490);
    - ``rowtransfers`` grows with ``pop.l("PTOTL") = p_popT`` (:165, 171;
      ``ifRowTransfersPop``), or with ``p_GDP`` (:172).
    """
    if ctx.prior is None:
        return
    m, t, prior = ctx.model, ctx.period.name, ctx.prior.name
    data = ctx.template.data()
    gdp, pop = _param(data, "p_GDP"), _param(data, "p_popT")
    labour = _members(data, "l")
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
        if name == "atFmSup" and key[0] in labour:
            return last * growth["labour"]
        if name == "rowtransfers":
            return last * growth["transfers"]
        return last

    names = set(m.var_names())
    for name in sorted(names):
        held = m.fixed_cells(name, t)
        if not held:
            continue
        if name.endswith("_lag"):
            source = m.values(name.removesuffix("_lag"), prior)
            _move_fixed(m, name, t, {k: source[k] for k in held})
            continue
        last = m.values(name, prior)
        _move_fixed(m, name, t, {k: level(name, k, last[k]) for k in held})


# ── start_from_last_year: resLastYear.inc ───────────────────────────────────

# resLastYear.inc's rules, by the factor last year's level is multiplied by:
# 1 (a copy), the volume factor p_updateFac("","") (its rgovBalance reads
# p_updateFac(""," "), the same label), the value factor "v" or the price
# factor "p" (resLastYear.inc:42-406; a family's last assignment counts).
FLAT = frozenset(
    {
        "xfac", "pxfac", "pxfacInd", "pxfac_preTax", "lambdaxfac", "yieldLnd",  # :42-50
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
    }
)  # fmt: skip
VALUE = frozenset(
    {
        "yh", "yhDsp", "yg", "ygov", "gtax", "dgovtax", "govBalance",
        "primaryBalance", "fiscalBalance", "entrY", "savEntr", "savf", "bot",
        "transfers", "rowtransfers", "yf",  # :75-102
        "savh", "FundT", "FundG", "FundP", "FundF", "totTr",  # :120-128
        "prodInv", "gdpmp", "ygPit", "ygCit", "ygTot",  # :201, 262, 402-406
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
# Not in resLastYear.inc: the level inical.inc gave the solve year over ttCal
# (2014..2015), which is the 2014 level (atFmSup :1195, avgDebtInt :227-228).
CALIBRATED = frozenset({"atFmSup", "avgDebtInt"})
# resLastYear.inc copies these on the exported goods only (iExp): the goods
# GHA neither produces nor exports start at 0 (tPaf :393, chiP :433 copied
# flat, ygPaf :401 as a value). Upstream quirk, kept (ADR-0008).
EXPORTED_ONLY = {"tPaf": "flat", "tPaf0": "flat", "tPafD1": "flat",
                 "tPafM1": "flat", "chiP": "flat", "ygPaf": "value"}  # fmt: skip
# tPaf, tPaf0 and the goods-first families are indexed (i, ...); chiP (a, i)
GOOD_AT = {"chiP": 1}


def start_from_last_year(ctx: StepContext) -> None:
    """Set the start of every free cell of ``ctx.period`` as ``resLastYear.inc``
    does, from last year's levels: a copy, or the volume, value or price factor
    (``p_updateFac``, :20-29), the per-capita and population rules, and 0 for
    a cell the file does not set (the exported-goods quirks). No-op for the
    first period. Run after ``advance_year``."""
    if ctx.prior is None:
        return
    t, prior = _years(ctx)
    m = ctx.model
    data = ctx.template.data()
    gdp, pop = _param(data, "p_GDP"), _param(data, "p_popT")
    pop_age = _param(data, "p_popAge0")
    exported = _members(data, "iExp")
    tl, pl = t.lower(), prior.lower()
    # resLastYear.inc:20-29: the volume factor is GDP growth, at least
    # 1 - depr + 0.01 in the first year after the base (depr of the solve year
    # before the solve: its calibrated level, last year's); "p" = 1 with no
    # year before last; "v" = volume x price
    gdp_growth = gdp[(tl,)] / gdp[(pl,)]
    volume = max(1 - m.value("depr", (), prior) + 0.01, gdp_growth)
    price = 1.0
    value = volume * price
    pop_growth = pop[("ptotl", tl)] / pop[("ptotl", pl)]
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
            return lambda _k, x: x
        if name in EXPORTED_ONLY:
            f, at = factor[EXPORTED_ONLY[name]], GOOD_AT.get(name, 0)
            return lambda k, x: x * f if k[at] in exported else 0.0
        if name in ("uh", "mmuh"):  # :160-161, per capita: GDP over population
            return lambda _k, x: x * gdp_growth / pop_growth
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

    for name in m.var_names():
        if name.endswith("_lag"):
            continue
        held = m.fixed_cells(name, t)
        free = [k for k in m.var_cells(name, t) if k not in held]
        if not free:
            continue
        f = rule(name)
        last = m.values(name, prior)
        m.set_values(name, t, {k: f(k, last[k]) for k in free})
