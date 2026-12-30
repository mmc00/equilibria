"""The decomposition of the regional EV, as ``gtapv7.tab`` section 11-5 writes it.

GEMPACK splits the EV of each region into what taxes, endowments, technology,
population, the terms of trade and the investment-saving prices contribute
(``E_EV_ALT`` and the ``CNT*`` equations). Each contribution is an integral along the
path of the shock, ``∫ S · tax · dq`` or ``∫ S · value · dln p``, where ``S`` is
``EVSCALFACT``, the EV dollars of one dollar of income at current prices.

:func:`add_up` takes the levels of the points of that path and integrates between each
two of them, with quantities and prices moving log-linearly and tax wedges linearly in
between. The error falls with the square of the number of steps. The contributions are
added up on their own, not made to sum to the EV: what is left (``residual``) measures
that error.

Everything here works on plain level tables, so Pyomo and family (JAX) runs share it;
``equilibria.gtap.welfare_decomposition`` is the door.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from equilibria.compare.gtap7_report import REPORT_VARS, report_pct
from equilibria.compare.gtap7_side import EQ_VARS, MARGIN_AGENT, gempack_pct

Levels = Mapping[str, Mapping[tuple[str, ...], float]]
Pair = tuple[float, float]  # a level at the start and at the end of a step
Cells = dict[tuple[str, ...], Pair]

#: technology instrument -> GEMPACK's TECHTYPE
TECH = {
    "axp": "output",
    "lambdaf": "primfac",
    "lambdava": "v_added",
    "lambdamg": "transp",
    "lambdam": "import",
}
#: Model variables the decomposition reads.
VARS = tuple(dict.fromkeys((*EQ_VARS, *REPORT_VARS, "dintx", "mintx", "pop", *TECH)))

#: GEMPACK's CTAX, in its order: the taxes of the allocative effect.
TAXES = (
    "prodtax", "pfacttax", "inctax", "inputtax", "contax", "invtax", "govtax", "xtax",
    "mtax",
)  # fmt: skip
TECHTYPES = ("output", "primfac", "v_added", "transp", "import")
#: Our column -> GEMPACK's (header ``A`` of ``decomp.har``, set COLUMN).
COLUMNS = {
    "allocative": "alloc_A1",
    "endowment": "ENDWB1",
    "technology": "tech_C1",
    "population": "pop_D1",
    "terms_of_trade": "tot_E1",
    "investment_saving": "IS_F1",
}
_AGENT_TAX = {"hhd": "contax", "gov": "govtax", "inv": "invtax"}

# Simpson's rule on 8 intervals of a step
_T = np.linspace(0.0, 1.0, 9)
_W = np.array([1, 4, 2, 4, 2, 4, 2, 4, 1]) / 24.0


@dataclass
class Point:
    """One solved point of the path: the model's levels (keys end with the period) and
    the EV shadow system there (``regional_ev``'s ``shadow``)."""

    levels: Levels
    shadow: Mapping[str, Mapping[tuple[str, ...], Pair]]


def add_up(
    points: Sequence[Point], params: Any, pre: str = "check", post: str = "shock"
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """``(taxes, rest)``: per region, the allocative effect by GEMPACK's CTAX, and the
    other contributions (``endowment``, ``population``, ``terms_of_trade``,
    ``investment_saving`` and one entry per TECHTYPE), in units of ``regy``.

    ``points`` are the path after ``pre``, in order; the last one is the full shock."""
    regions = list(params.sets.r)
    taxes = {r: dict.fromkeys(TAXES, 0.0) for r in regions}
    rest = {
        r: dict.fromkeys(
            ("endowment", "population", "terms_of_trade", "investment_saving",
             *TECHTYPES), 0.0
        )
        for r in regions
    }  # fmt: skip
    before: Point | None = None
    for point in points:
        _Step(before, point, params, pre, post, taxes, rest).add()
        before = point
    return taxes, rest


class _Step:
    """The contributions between two points of the path."""

    def __init__(
        self,
        before: Point | None,
        point: Point,
        params: Any,
        pre: str,
        post: str,
        taxes: dict[str, dict[str, float]],
        rest: dict[str, dict[str, float]],
    ) -> None:
        from equilibria.blocks.gtap._derived_params import capital_factors, xscale_data

        s = params.sets
        self.p, self.taxes, self.rest = params, taxes, rest
        self.regions, self.acts = list(s.r), set(s.a)
        self.xscale = dict(xscale_data(params, s))
        self.levels = _step_levels(before, point, pre, post)
        self.pre, self.post = pre, post
        pct, _ = gempack_pct(self.levels, self.xscale, pre, post)
        more, _ = report_pct(
            self.levels, pct, self.xscale, set(s.mf) | set(s.sf), pre, post,
            capital_factors(s),
        )  # fmt: skip
        # E_pxwwld, the price of world trade the other prices are measured against
        self.ln_pxwwld = math.log(1.0 + more["pxwwld"][()] / 100.0)
        pop, regy, phi = (self.cells(v) for v in ("pop", "regy", "phi"))
        self.ln_pop = {r: math.log(pop[(r,)][1] / pop[(r,)][0]) for r in self.regions}
        self.income_ev: dict[str, Pair] = {}
        self.scale: dict[str, np.ndarray] = {}
        for r in self.regions:
            k = (r,)
            start = (
                (phi[k][0], regy[k][0])
                if before is None
                else (before.shadow["phi"][k][1], before.shadow["regy"][k][1])
            )
            end = (point.shadow["phi"][k][1], point.shadow["regy"][k][1])
            self.income_ev[r] = (start[1], end[1])
            # EVSCALFACT = (UTILELASEV / UTILELAS) · (INCOMEEV / INCOME)
            self.scale[r] = _path(
                *(
                    e * y / (phi[k][i] * regy[k][i])
                    for i, (e, y) in enumerate((start, end))
                )
            )

    def cells(self, var: str) -> Cells:
        out: dict[tuple[str, ...], list[float]] = defaultdict(lambda: [0.0, 0.0])
        for (*idx, period), x in self.levels[var].items():
            if period == self.pre:
                out[tuple(idx)][0] = x
            elif period == self.post:
                out[tuple(idx)][1] = x
        return {k: (a, b) for k, (a, b) in out.items()}

    def unscaled(self, var: str, agent_pos: int) -> Cells:
        """A quantity in data units (the model multiplies each agent's by ``xscale``)."""
        return {
            k: _map(lambda x, k=k: x / self.xscale.get((k[0], k[agent_pos]), 1.0), t)
            for k, t in self.cells(var).items()
        }

    # --- the three integrals -----------------------------------------------------------

    def quantity(self, r: str, wedge: Pair, q: Pair) -> float:
        """``∫ S · wedge · q · (dln q − dln pop)``."""
        if q[0] <= 0.0 or q[1] <= 0.0:
            return 0.0
        w = wedge[0] + (wedge[1] - wedge[0]) * _T
        area = float((_W * self.scale[r] * w * _path(*q)).sum())
        return area * (math.log(q[1] / q[0]) - self.ln_pop[r])

    def price(self, r: str, q: Pair, p: Pair) -> float:
        """``∫ S · p · q · (dln p − dln pxwwld)``."""
        if q == (0.0, 0.0) or p[0] <= 0.0 or p[1] <= 0.0:
            return 0.0
        area = float((_W * self.scale[r] * _path(*q) * _path(*p)).sum())
        return area * (math.log(p[1] / p[0]) - self.ln_pxwwld)

    def tech(self, instrument: str, region_pos: int, value: Cells) -> None:
        """``∫ S · value · dln shift`` of every shifted cell of a technology instrument."""
        for k, (a, b) in self.cells(instrument).items():
            if a != b and k in value:
                r = k[region_pos]
                area = float((_W * self.scale[r] * _path(*value[k])).sum())
                self.rest[r][TECH[instrument]] += area * math.log(b / a)

    # --- the contributions -------------------------------------------------------------

    def add(self) -> None:
        self._production_and_factors()
        self._purchases()
        self._trade()
        self._saving_and_population()

    def _production_and_factors(self) -> None:
        make, basic, supply = (self.cells(v) for v in ("x", "pp_rai", "p_rai"))
        vos: dict[tuple[str, ...], Pair] = defaultdict(lambda: (0.0, 0.0))
        for k, q in make.items():  # (r, a, c)
            self.taxes[k[0]]["prodtax"] += self.quantity(
                k[0], _sub(basic[k], supply[k]), q
            )
            vos[k[:2]] = _add(vos[k[:2]], _mul(supply[k], q))
        self.tech("axp", 0, vos)
        va, pva = self.unscaled("va", 1), self.cells("pva")
        self.tech("lambdava", 0, {k: _mul(pva[k], q) for k, q in va.items()})
        paid, market, received = (self.cells(v) for v in ("pfa", "pf", "pfy"))
        xf = self.unscaled("xf", 2)
        for k, q in xf.items():  # (r, e, a)
            r, tax = k[0], self.taxes[k[0]]
            tax["pfacttax"] += self.quantity(r, _sub(paid[k], market[k]), q)
            tax["inctax"] += self.quantity(r, _sub(market[k], received[k]), q)
            self.rest[r]["endowment"] += self.quantity(r, received[k], q)
        self.tech("lambdaf", 0, {k: _mul(paid[k], q) for k, q in xf.items()})

    def _purchases(self) -> None:
        for q_name, rate_name, p_name in (
            ("xda", "dintx", "pd"),
            ("xma", "mintx", "pmt"),
        ):
            rate, price = self.cells(rate_name), self.cells(p_name)
            for k, q in self.unscaled(q_name, 2).items():  # (r, c, agent)
                r, c, agent = k
                name = "inputtax" if agent in self.acts else _AGENT_TAX.get(agent)
                if name is not None and k in rate:
                    wedge = _mul(price[(r, c)], rate[k])
                    self.taxes[r][name] += self.quantity(r, wedge, q)

    def _trade(self) -> None:
        xw, pe, fob, cif, pm = (
            self.cells(v) for v in ("xw", "pe", "pefob", "pmcif", "pm")
        )
        for k, q in xw.items():
            s, _, d = k
            self.taxes[s]["xtax"] += self.quantity(s, _sub(fob[k], pe[k]), q)
            self.taxes[d]["mtax"] += self.quantity(d, _sub(pm[k], cif[k]), q)
            self.rest[s]["terms_of_trade"] += self.price(s, q, fob[k])
            self.rest[d]["terms_of_trade"] -= self.price(d, q, fob[k])
        self.tech("lambdam", 2, {k: _mul(pm[k], q) for k, q in xw.items()})
        pd = self.cells("pd")
        for (r, c, agent), q in self.unscaled("xda", 2).items():
            if agent == MARGIN_AGENT:
                self.rest[r]["terms_of_trade"] += self.price(r, q, pd[(r, c)])
        freight, ptmg = self.cells("xmgm"), self.cells("ptmg")
        for k, q in freight.items():  # (m, s, c, d)
            self.rest[k[3]]["terms_of_trade"] -= self.price(k[3], q, ptmg[k[:1]])
        self.tech("lambdamg", 3, {k: _mul(ptmg[k[:1]], q) for k, q in freight.items()})

    def _saving_and_population(self) -> None:
        pinv, end, stock, psave, saving = (
            self.cells(v) for v in ("pi", "kapEnd", "kstock", "psave", "rsav")
        )
        bench = self.p.benchmark
        for r in self.regions:
            k, rest = (r,), self.rest[r]
            # NETINV = pinv · (ke − kb), investment net of depreciation
            rest["investment_saving"] += self.price(r, _sub(end[k], stock[k]), pinv[k])
            rest["investment_saving"] -= self.price(
                r, _div(saving[k], psave[k]), psave[k]
            )
            vkb = float(bench.vkb.get(r, 0.0))
            rate = float(bench.vdep.get(r, 0.0)) / vkb if vkb > 0.0 else 0.0
            vdep = _map(lambda x, rate=rate: rate * x, pinv[k])
            rest["endowment"] -= self.quantity(r, vdep, stock[k])
            income = float((_W * _path(*self.income_ev[r])).sum())
            rest["population"] += income * self.ln_pop[r]


def _step_levels(before: Point | None, point: Point, pre: str, post: str) -> Levels:
    """The tables of ``point`` with ``before`` in the place of ``pre``."""
    if before is None:
        return point.levels
    return {
        name: {
            **{k: x for k, x in cells.items() if k[-1] != pre},
            **{
                (*k[:-1], pre): x
                for k, x in before.levels[name].items()
                if k[-1] == post
            },
        }
        for name, cells in point.levels.items()
    }


def _path(a: float, b: float) -> np.ndarray:
    """The level along a step: log-linear, or a straight line when a sign or a 0 rules
    that out."""
    if a > 0.0 and b > 0.0:
        return a * (b / a) ** _T
    return a + (b - a) * _T


def _map(f: Callable[[float], float], a: Iterable[float]) -> Pair:
    x, y = a
    return f(x), f(y)


def _mul(a: Pair, b: Pair) -> Pair:
    return a[0] * b[0], a[1] * b[1]


def _div(a: Pair, b: Pair) -> Pair:
    return a[0] / b[0], a[1] / b[1]


def _add(a: Pair, b: Pair) -> Pair:
    return a[0] + b[0], a[1] + b[1]


def _sub(a: Pair, b: Pair) -> Pair:
    return a[0] - b[0], a[1] - b[1]


__all__ = ["COLUMNS", "Point", "TAXES", "TECHTYPES", "VARS", "add_up"]
