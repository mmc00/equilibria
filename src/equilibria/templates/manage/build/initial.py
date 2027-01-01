"""MANAGE's base year from the bridge file (``inc/Base.inc`` and ``inc/cal/inical.inc``).

:func:`calibrate_country` gives what ``load_bau`` reads from a GAMS run: the sets, the
parameters, the 2014 level of every variable and the cells that are fixed. All in the units
the model is solved in (GDP = 100,000).

It is the part of the program that a GTAP country uses. Left out, because the bridge file of
GTAP never has them: changes in stocks, margins, value added tax, endogenous technology,
climate damages and several households. A bridge file with one of them is refused.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from equilibria.babel.gdx.reader import read_gdx, read_parameter_values
from equilibria.templates.manage.build.bridge import BASE_YEAR, LAST_PROJECTED, Bridge
from equilibria.templates.manage.build.demand import fit_cde
from equilibria.templates.manage.build.emissions import (
    ANIMALS,
    CROPS,
    ELECTRICITY,
    GASES,
    INVENTORIES,
    WASTE_SECTORS,
    Emissions,
    country_emissions,
)
from equilibria.templates.manage.build.tables import Table, number, ratio, share, table
from equilibria.templates.manage.calibration import SAVF_EXO_REL
from equilibria.templates.manage.data import MANAGEData
from equilibria.templates.manage.intrinsics import ncp_vu_pow, sigmoid
from equilibria.templates.manage.vintages import NEW

T0 = str(BASE_YEAR)
GDP = 1e5  # of the base year, in the units of the model
LAST_YEAR = 2030
ROUNDING = 1e-4  # of a GDP of 100,000: below it a cell is an error of the balancing
TOP = "f-top"
AIR_POLLUTANTS = ("BC", "CO", "NH3", "NMVOC", "noX", "OC", "PM10", "PM2_5", "SO2")
LAND_COVER = (
    "BuiltUpLand", "cropLand", "pastureLand", "forest", "Forestland", "SavnGrasland",
    "Shrubland", "Otherland", "unManagedForest",
)  # fmt: skip
REVENUES = (
    "FacLand", "FacNatres", "FacLab", "FacCap", "psb", "Prd", "Phn", "Exp", "Imp", "Emi",
    "EmiXP", "Pit", "Cit", "VatDom", "VatImp", "Paf",
)  # fmt: skip
AGES = ("P1564", "PLT15", "P65UP")  # in the order GAMS has them
COHORTS = ("P1564", "pTotl", "PLT15", "P65UP")
Labels = tuple[str, ...]


@dataclass
class _Country:
    """The calibration as it is made."""

    bridge: Bridge
    years: Labels
    vintages: bool = False  # old and new capital (``templates.manage.vintages``)
    sam: Table = field(default_factory=Table)  # (receiver, payer)
    scale: dict[str, float] = field(default_factory=dict)
    sets: dict[str, tuple[Labels, ...]] = field(default_factory=dict)
    params: dict[str, Table] = field(default_factory=dict)
    base: dict[str, Table] = field(default_factory=dict)
    fixed: dict[str, Table] = field(default_factory=dict)
    rates: dict[str, float] = field(default_factory=dict)

    def one(self, name: str) -> Labels:
        """The members of a set of one index."""
        return tuple(e for (e,) in self.sets[name])

    def add(self, name: str, members: Iterable[str | Labels]) -> None:
        rows = [m if isinstance(m, tuple) else (m,) for m in members]
        self.sets[name] = tuple(dict.fromkeys(rows))

    def level(self, name: str, cells: Any) -> Table:
        out = table(cells) if isinstance(cells, Mapping) else number(cells)
        self.base[name] = out
        return out

    def hold(self, name: str, cells: Any, *, base: bool = True) -> Table:
        """``name`` at ``cells`` in the base year, and fixed there in every year
        (``base=False``: in every year but the first). A cell at 0 is fixed at 0."""
        cells = dict(cells) if isinstance(cells, Mapping) else {(): cells}
        rows = {k if isinstance(k, tuple) else (k,): v for k, v in cells.items()}
        years = self.years if base else self.years[1:]
        self.fixed[name] = Table({(*k, y): v for k, v in rows.items() for y in years})
        return self.level(name, rows)

    def always(self, name: str, cells: Any) -> Table:
        """A parameter with the same ``cells`` in every year."""
        rows = table(cells) if isinstance(cells, Mapping) else number(cells)
        self.params[name] = Table(
            {(*k, y): v for k, v in rows.items() for y in self.years}
        )
        return rows

    def param(self, name: str, cells: Any) -> Table:
        out = table(cells) if isinstance(cells, Mapping) else number(cells)
        self.params[name] = out
        return out

    def default(self, name: str) -> float:
        return self.bridge.default[name.lower()]

    def tax(
        self,
        name: str,
        rate: Mapping,
        shifts: tuple[Iterable[str], ...],
        *,
        multiplied: bool = True,
        total: Iterable | None = None,
    ) -> Table:
        """The rate of a tax, ``(t0 + D0 + D1 + ...) * M0 * M1 * ...``, where the ``D``
        are 0 and the ``M`` are 1: the instruments of the simulations. ``total`` has the
        cells whose rate is fixed after the base year; the others have an equation."""
        kinds = [("D", 0.0)] + ([("M", 1.0)] if multiplied else [])
        for letter, value in kinds:
            stem = "TExp" if (name, letter) == ("tExp", "M") else name
            self.hold(f"{stem}{letter}0", value)
            for n, labels in enumerate(shifts, start=1):
                self.hold(f"{name}{letter}{n}", dict.fromkeys(labels, value))
        found = self.hold(f"{name}0", rate)
        if total is not None:
            rows = [k if isinstance(k, tuple) else (k,) for k in total]
            self.hold(name, {k: found[k] for k in rows}, base=False)
        self.level(name, found)
        return found


def _accounts(c: _Country) -> None:
    """The sets of the bridge file and the SAM in the units of the model."""
    given = c.bridge.settings
    if given.sets["adpinv"] or given.sets["stb"]:
        raise NotImplementedError("a bridge file with changes in stocks or adaptation")
    accounts = given.members("is")
    names = {a.lower(): a for a in accounts}
    of = lambda letter: [a for a in accounts if a[:2].lower() == f"{letter}-"]  # noqa: E731
    pairs = given.params["pnest"]
    in_nests = {n for _, child, parent in pairs for n in (child, parent)}
    order = [a for a in accounts if a in in_nests]
    order += [n for n in dict.fromkeys(k for _, a, b in pairs for k in (a, b)) if n not in order]  # fmt: skip
    for name, members in {
        "is": (*accounts, *order, "sumInst"), "a": of("a"), "i": of("c"), "h": of("h"),
        "entr": of("e"), "gov": of("g"), "fpNest": order,
        "fpPar": [n for n in order if n in {p for *_, p in pairs}],
        "fp": [f for f in of("f") if f in in_nests and f != TOP],
        "em": (*GASES, *AIR_POLLUTANTS), "ema": AIR_POLLUTANTS, "g": REVENUES,
        "n": ("d", "x", "m"), "lCov": LAND_COVER, "ghgInv": INVENTORIES,
        "nipa": ("expo", "impo", "cons", "govt", "invt", "ginv"),
        "pollType": ("GHGs", "PMTF", "Acid", "TOFP", "PMTn", "AirT"),
        "age": AGES, "cohorts": COHORTS, "t0": (T0,), "tt": c.years, "tNext": c.years[1:],
        "v": ("",), "vf": ("",), "old": ("",), "oldf": ("",), "new": (), "newf": (),
    }.items():  # fmt: skip
        c.add(name, members)
    for name in ("inv", "ginv", "row", "debt", "l", "cap", "lnd", "natres", "e"):
        c.add(name, given.members(name))
    c.add("nrgFac", given.members("nrgfac"))
    if len(c.one("h")) != 1:
        raise NotImplementedError("MANAGE's build has one household")
    inst = (*c.one("h"), *c.one("gov"), *c.one("entr"), *c.one("row"))
    final = (*c.one("gov"), *c.one("ginv"), *c.one("inv"))
    c.add("inst", inst)
    c.add("instTot", ("sumInst", *inst))
    c.add("mapInst", [(i, i) for i in inst])
    c.add("dinst", [i for i in inst if i not in c.one("row")])
    c.add("f", final)
    c.add("oa", (*c.one("h"), *final))
    c.add("aa", (*c.one("a"), *c.one("i"), *c.one("oa")))
    c.add("aaIn", (*c.one("a"), *c.one("oa")))
    c.add("mapAagr", given.sets["mapaagr"])
    c.add("fpNestI", [i for i in of("c") if i in in_nests])
    c.add("aagr", [group for group, _ in given.sets["mapaagr"]])
    c.add("mapage", [(a, k) for a in AGES for k in (a, "pTotl")])
    c.add(
        "mapn",
        [(o, n) for name, n in (("h", "cons"), ("gov", "govt"), ("ginv", "ginv"), ("inv", "invt")) for o in c.one(name)],
    )  # fmt: skip
    kinds = {k.lower(): a.lower() for k, a in given.sets["maptax"]}
    if kinds["vat"] != "na" or kinds["psb"] != "na":
        raise NotImplementedError("a bridge file with VAT or subsidies on production")
    for kind in ("dtx", "ptx", "stx", "mtx", "etx"):
        c.add(kind, [names[kinds[kind]]])

    factor = GDP / c.default("gdp")
    c.scale = {
        "reScale": c.default("inscale") / factor,
        "reEscale": 1.0,
        "usd": c.default("usd"),
        "inScale": factor,
    }
    c.sam = Table(
        {
            (names[row.lower()], names[col.lower()]): value * factor
            for (row, col), value in c.bridge.sam.items()
            if abs(value) > 1e-20
        }
    )
    for f in c.one("fp"):  # a subsidy cannot be all of a payment: both are rounding
        tax = names.get(f"t-{f[2:].lower()}")
        for a in c.one("a"):
            if tax and c.sam[f, a] and c.sam[f, a] + c.sam[tax, a] <= 0:
                if c.sam[f, a] > ROUNDING:
                    raise ValueError(f"{a}: the subsidy to {f} is over what is paid")
                del c.sam[f, a], c.sam[tax, a]
    (inv,), (gov,), (entr,) = c.one("inv"), c.one("gov"), c.one("entr")
    if c.sam[inv, gov] < 0:  # the enterprises lend to a government in deficit
        c.sam[gov, entr] -= c.sam[inv, gov]
        c.sam[inv, entr] += c.sam[inv, gov]
        del c.sam[inv, gov]
    (debt,), (row,) = c.one("debt"), c.one("row")
    if c.sam[row, debt] and not c.default("debtstkf0"):
        # upstream has a country with no data on debt pay 0.05 on none, which the model
        # loses: here it is a transfer
        c.sam[row, gov] += c.sam[row, debt]
        c.sam[debt, gov] -= c.sam[row, debt]
        del c.sam[row, debt]
    lenders = [i for i in inst if c.sam[debt, i] and i not in (gov, row)]
    c.add("instd", lenders or c.one("h"))
    c.add("instf", [row] if c.sam[debt, row] or c.sam[row, debt] else [])
    c.add("instfd", (*c.one("instd"), *c.one("instf")))
    c.params["sam"] = c.sam

    codes: dict[str, dict[str, list[str]]] = {}
    into = {a.lower(): b for a, b in given.sets["mapis"]}
    for name in ("mapagtap", "mapcgtap"):
        found: dict[str, list[str]] = defaultdict(list)
        for code, account in given.sets[name]:
            found[code.lower()].append(into[account.lower()])
        codes[name] = found
    c.add("crops", [a for g in CROPS for a in codes["mapagtap"][g]])
    c.add("anim", [a for g in ANIMALS for a in codes["mapagtap"][g]])
    c.add("frs", codes["mapagtap"]["frs"])
    c.add("aElec", [a for g in ELECTRICITY for a in codes["mapagtap"][g]])
    c.add("iElec", [a for g in ELECTRICITY for a in codes["mapcgtap"][g]])


def _paths(c: _Country) -> None:
    """GDP and population of every year."""
    pop = {
        (age, year): value * c.default("pscale") / c.scale["reScale"]
        for (age, year), value in c.bridge.population.items()
    }
    pop = {(a.upper(), y): v for (a, y), v in pop.items()}
    by_age = c.param("p_popAge0", {(y, a): pop[a, y] for y in c.years for a in AGES})
    total = {(k, y): sum(by_age[y, a] for a, into in c.sets["mapage"] if into == k) for k in COHORTS for y in c.years}  # fmt: skip
    c.param("p_popT", total)
    c.param("p_pop0", {k: total[k, T0] for k in COHORTS})
    c.level("pop", {k: total[k, T0] for k in COHORTS})
    c.level("popAge", {a: by_age[T0, a] for a in AGES})
    c.level("deprate", {k: total[k, T0] / total["P1564", T0] for k in COHORTS})
    c.param("p_GDPProj", {y: c.bridge.growth.get(y, 0.0) for y in c.years[1:]})
    level = c.param("p_GDP", {T0: c.base["gdpmp"][()]})
    head, planned = Table(), Table()
    head[T0] = level[T0] / total["pTotl", T0]
    birth, survive = Table(), Table()
    for before, y in zip(c.years, c.years[1:], strict=False):
        level[y] = (1 + c.params["p_GDPProj"][y] / 100) * level[before]
        head[y] = level[y] / total["pTotl", y]
        planned[y] = head[y] / head[before] * 100 - 100
        birth[y] = by_age[y, AGES[0]] / total["P1564", before]
        for younger, age in zip(AGES, AGES[1:], strict=False):
            survive[age, y] = by_age[y, age] / by_age[before, younger]
    c.params |= {"p_GDPpc": head, "p_GDPpcProj": planned}
    c.param("p_ggdppcT", {k: v * 0.01 for k, v in planned.items()})
    c.fixed["brateU"], c.fixed["drate"] = birth, survive
    c.fixed["rgdpmp"] = Table({(y,): level[y] for y in c.years[1:]})
    c.level("rgdppc", level[T0] / total["pTotl", T0])
    # labour grows with the working age, and transfers from abroad with the population
    work = {y: total["P1564", y] / total["P1564", T0] for y in c.years}
    people = {y: total["pTotl", y] / total["pTotl", T0] for y in c.years}
    for name, growth, who in (
        ("atFmSup", work, c.one("l")),
        ("rowtransfers", people, c.one("inst")),
    ):
        for key in c.fixed[name]:
            if key[0] in who:
                c.fixed[name][key] *= growth[key[-1]]


def _production_nests(c: _Country) -> dict[str, dict[str, dict[str, float]]]:
    """The nests of each activity: ``{activity: {child: {parent: share}}}``, a share of 0
    where the bridge file has one."""
    general: dict[str, dict[str, float]] = defaultdict(dict)
    own: dict[str, dict[str, dict[str, float]]] = {a: defaultdict(dict) for a in c.one("a")}  # fmt: skip
    for (activity, child, parent), value in c.bridge.settings.params["pnest"].items():
        if activity.lower() == "all":
            general[child][parent] = value
        else:
            own[activity][child][parent] = value
    goods = set(c.one("fpNestI"))
    for nests in own.values():
        for child, parents in general.items():
            for parent, value in parents.items():
                nests[child].setdefault(parent, value)
        filled = {p for parents in nests.values() for p in parents}
        for good in goods - {k for k, v in nests.items() if v}:
            for parent in c.one("fpPar"):
                if parent not in filled:
                    nests[good][parent] = 1.0
    return {a: {k: v for k, v in nests.items() if v} for a, nests in own.items()}


def _leaves(nests: Mapping[str, Mapping[str, float]], bottom: set[str]) -> Table:
    """The part of each good or factor that goes into each nest, by any way."""
    out = Table()

    def climb(leaf: str, node: str, part: float) -> None:
        for parent, value in nests.get(node, {}).items():
            if value:
                out[leaf, parent] += part * value
                climb(leaf, parent, part * value)

    for leaf in bottom:
        climb(leaf, leaf, 1.0)
        if not math.isclose(out[leaf, TOP], 1.0, rel_tol=1e-9):
            raise ValueError(f"{leaf} is not fully used in the production nests")
    return out


def _physical_units(c: _Country, energy: Table) -> tuple[Table, Table]:
    """The prices that make a quantity physical: tonnes for the crops and energy content
    for the energy goods."""
    given = c.bridge
    tons = {
        a: v * c.scale["inScale"]
        for (a, what, _), v in given.activity.items()
        if what == "physProd"
    }
    price = Table({(i,): 1.0 for i in c.one("i")})
    for good in c.one("i"):
        sold = {a: c.sam[a, good] for a in c.one("a") if c.sam[a, good]}
        if any(tons.get(a, 0.0) for a in sold):
            price[good] = sum(v / tons[a] for a, v in sold.items())
    abroad = Table(price)
    for good in c.one("e"):
        if not any(c.sam[a, good] for a in c.one("a")):
            price[good] = 1.0
    users = c.one("is")
    for good in {g for g, _ in energy}:
        spent = sum(c.sam[good, u] for u in users if energy[good, u])
        used = sum(energy[good, u] for u in users if c.sam[good, u])
        used *= c.scale["inScale"] * 1e3
        if used:
            price[good] = min(10.0, max(0.01, spent / used))
    return price, abroad


def _production_and_trade(c: _Country, energy: Table) -> None:
    """Output, the make matrix, exports, imports and what each agent pays."""
    sam, activities, goods = c.sam, c.one("a"), c.one("i")
    (row,), (ptx,), (stx,), (mtx,), (etx,) = (
        c.one(n) for n in ("row", "ptx", "stx", "mtx", "etx")
    )
    ps, psbm = _physical_units(c, energy)
    first = Table(ps)  # the price of a good that is not imported

    cost = Table()
    for (_, col), value in sam.items():
        cost[col] += value
    live = [a for a in activities if cost[a]]
    c.add("aact", live)
    c.level("pp", dict.fromkeys(activities, 1.0))
    c.tax("tpsb", dict.fromkeys(live, 0.0), (activities,), total=live)
    paid = {a: sam[ptx, a] / (cost[a] - sam[ptx, a]) for a in live}
    prd = c.tax("tPrd", paid, (activities,), total=live)
    none = dict.fromkeys(activities, 0.0)
    c.tax("tPhn", none, (activities, c.one("aagr")), multiplied=False, total=live)
    px = c.level("px", {a: 1 / (1 + prd[a]) for a in activities})
    xp = c.level("xp", {a: cost[a] for a in live})
    x = Table({(a, i): sam[a, i] / ps[i] for a in activities for i in goods if sam[a, i]})  # fmt: skip
    xs = c.level("xs", {i: sum(x[a, i] for a in activities) for i in goods})
    c.level("x", x)
    c.hold("delst", dict.fromkeys(goods, 0.0))
    c.hold("mdelst", dict.fromkeys(goods, 0.0))
    made = [i for i in goods if xs[i]]
    bought = [i for i in goods if sam[row, i]]
    sent = [i for i in goods if sam[i, row]]
    c.add("iAct", made)
    c.add("iImp", bought)
    c.add("iExp", sent)

    c.level("er", 1.0)
    c.fixed["er"] = Table({(y,): 1.0 for y in c.years[1:]})
    pwm = c.hold("pwmROW", {i: psbm[i] if i in bought else first[i] for i in goods})
    c.level("pwm", pwm)
    duty = {i: ratio(sam[mtx, i], sam[row, i]) if i in bought else 0.0 for i in goods}
    imp = c.tax("tImp", duty, (goods,), total=bought)
    xm = c.level("xm", {i: sam[row, i] / pwm[i] for i in bought})
    pe = {i: ps[i] if i in sent else 1.0 for i in goods}
    xe = c.level("xe", {i: (sam[i, row] - sam[etx, i]) / pe[i] for i in sent})
    rate = {i: sam[etx, i] / (pe[i] * xe[i]) if i in sent else 0.0 for i in goods}
    exp = c.tax("tExp", rate, (goods,), total=sent)
    pwe = {i: pe[i] * (1 + exp[i]) if i in sent else 1.0 for i in goods}
    margins = [(i, n) for i in goods for n in c.one("n")]
    there = {"d": goods, "x": sent, "m": bought}
    c.hold("tmg", {(i, n): 0.0 for i, n in margins if i in there[n]})
    c.hold("pmarg", dict.fromkeys(goods, 1.0))
    c.tax(
        "tVat",
        dict.fromkeys(margins, 0.0),
        (goods, c.one("n")),
        total=[k for k in margins if k[0] in made],
    )

    xd = c.level("xd", {i: xs[i] - xe[i] for i in goods if _positive(xs[i], xe[i], i)})
    home = [i for i in goods if xd[i]]
    c.add("iDom", home)
    pd = {i: ps[i] if i in home else 1.0 for i in goods}
    pda = c.level("pda", pd)
    pma = c.level("pma", {i: pwm[i] * (1 + imp[i]) for i in goods})
    pa, xat = Table(first), Table()
    for i in goods:
        if both := xd[i] + xm[i]:
            worth = pda[i] * xd[i] + pma[i] * xm[i]
            pa[i] = worth / both
            xat[i] = worth / pa[i]
    c.level("pa", pa)
    c.level("xat", xat)
    used = [i for i in goods if xat[i]]
    c.add("iArm", used)
    agents = c.one("aaIn")
    sales = {i: ratio(sam[stx, i], pa[i] * xat[i]) for i in goods}
    c.hold("tmAll", 1.0)
    cells = [(i, j) for i in goods for j in agents if sam[i, j]]
    both_ = {(i, j): sales[i] for i in goods for j in agents}
    c.tax("tPaf", both_, (goods, c.one("aa")))
    paf = c.level("tPaf", {k: sales[k[0]] for k in cells})
    c.hold("tPaf", {k: sales[k[0]] for k in cells if k[0] in made}, base=False)
    c.base["tPaf"] = paf
    c.level("paf", {(i, j): (1 + paf[i, j]) * pa[i] for i, j in cells})
    xa = c.level("xa", {(i, j): sam[i, j] / ((1 + paf[i, j]) * pa[i]) for i, j in cells})  # fmt: skip
    c.add("xaact", cells)
    c.level("ygPaf", {i: sum(paf[i, j] * pa[i] * xa[i, j] for j in agents) for i in goods})  # fmt: skip

    _trade_shares(c, ps, pd, pe, pwe)
    electric = [(a, i) for a in c.one("aElec") for i in c.one("iElec") if xs[i]]
    c.level("ElecMix", {(a, i): x[a, i] / sum(x[b, i] for b in c.one("aElec")) for a, i in electric})  # fmt: skip
    # the units are now in the parameters p_chiP*, and the prices start at 1
    ones = dict.fromkeys(goods, 1.0)
    for name in ("ps", "pd", "pe", "pwe"):
        c.level(name, ones)
    c.hold("pweROW", ones)
    c.level("p", dict.fromkeys(x, 1.0))
    c.hold("chiP", {(a, i): ps[i] for a, i in x})

    c.level("totExp", total := sum(pwe[i] * xe[i] for i in sent))
    c.level("rTotExp", total)
    c.level("totimp", spent := sum(pwm[i] * xm[i] for i in bought))
    c.level("rtotimp", spent)
    for name in ("pexp", "pimp"):
        c.level(name, 1.0)
    c.level("bot", total - spent)
    c.rates |= {
        "Prd": sum(prd[a] * px[a] * xp[a] for a in live),
        "Exp": sum(xe[i] * pe[i] * exp[i] for i in sent),
        "Imp": sum(xm[i] * pwm[i] * imp[i] for i in bought),
        "Paf": sum(c.base["ygPaf"].values()),
    }


def _positive(output: float, exports: float, good: str) -> bool:
    if output - exports < 0:
        raise ValueError(f"{good}: exports are over production")
    return True


def _trade_shares(
    c: _Country, ps: Mapping, pd: Mapping, pe: Mapping, pwe: Mapping
) -> None:
    """The shares and elasticities of the make matrix, of imports and of exports."""
    goods, activities = c.one("i"), c.one("a")
    own = c.bridge.settings.params["compar"]
    x, xs, xp, xd, xe, xm, xat = (
        c.base[n] for n in ("x", "xs", "xp", "xd", "xe", "xm", "xat")
    )
    pda, pma, pa = (c.base[n] for n in ("pda", "pma", "pa"))

    def elasticity(name: str) -> Table:
        return table(
            {i: own.get((i, name), 0.0) or c.default(name) for i in goods}
        )  # fmt: skip

    supply, import_, export = (elasticity(n) for n in ("sigmas0", "sigmam0", "omegax0"))
    transform = c.default("omegap0")
    c.param("p_omegaM", elasticity("omegam0"))
    c.always("p_ap", {(a, i): share(v / xp[a], ps[i] ** -1, transform) for (a, i), v in x.items()})  # fmt: skip
    as_ = c.always(
        "p_as",
        {(a, i): share(v / xs[i], 1.0, supply[i]) for (a, i), v in x.items()},
    )
    c.always("p_gammaP", dict.fromkeys(x, 1.0))
    sellers = {i: sum(1 for a in activities if as_[a, i]) for i in goods}
    sold = {a: sum(1 for i in goods if x[a, i]) for a in activities}
    c.param("p_sigmaS", {i: math.inf if sellers[i] == 1 else supply[i] for i in goods})
    c.param("p_omegaP", {a: math.inf if sold[a] == 1 else transform for a in activities})  # fmt: skip
    c.param("p_sigmaM", import_)
    if any(math.isinf(v) for v in import_.values()):
        raise NotImplementedError("imports that substitute perfectly home goods")
    c.always("p_ad", {i: share(xd[i] / xat[i], pda[i] / pa[i], import_[i]) for i in goods if xd[i]})  # fmt: skip
    c.always("p_am", {i: share(xm[i] / xat[i], pma[i] / pa[i], import_[i]) for i in goods if xm[i]})  # fmt: skip
    made = c.one("iAct")

    def sent(quantity: float, price: float, good: str) -> float:
        e = export[good]
        relative = price / ps[good] if math.isinf(e) else ps[good] / price
        return share(quantity / xs[good], relative, e)

    gd = c.always("p_gd", {i: sent(xd[i], pd[i], i) for i in made})
    ge = c.always("p_ge", {i: sent(xe[i], pe[i], i) for i in made})
    c.param(
        "p_omegaX",
        {i: export[i] if gd[i] and ge[i] else math.inf for i in goods},
    )
    ones = dict.fromkeys(goods, 1.0)
    for name in ("p_gammaMd", "p_gammaMm", "p_gammaXd", "p_gammaXe", "p_gammaPWE"):
        c.always(name, ones)
    for name in ("p_chiPDa", "p_chiPMa", "p_chiPA"):
        c.param(name, ones)
    c.param("p_chiPD", pd)
    c.param("p_chiPE", pe)
    c.param("p_chiPs", ps)
    c.param("p_chiPWE", pwe)
    demand = elasticity("etae0")
    c.param("p_etaE", {i: demand[i] for i in c.one("iExp")})
    c.always("p_chiE", {i: xe[i] for i in c.one("iExp") if not math.isinf(demand[i])})


def _factors(c: _Country, labour: float, zones: Table, cover: Table) -> None:
    """Quantities and prices of the factors: labour in people, land in hectares."""
    sam, activities = c.sam, c.one("a")
    paid = {f: sum(sam[f, a] for a in activities) for f in c.one("fp")}
    active = [f for f in c.one("fp") if paid[f]]
    land = [f for f in c.one("lnd") if paid[f]]
    c.add("actFp", active)
    c.add("actFmp", active)
    c.add("actLnd", land)
    c.level("facty", paid)
    wages = sum(paid[f] for f in c.one("l"))
    cells = [(f, a) for f in active for a in activities if sam[f, a]]
    units = c.scale["inScale"] * c.scale["usd"] * 1e-3
    farm = {"cropLand": c.one("crops"), "pastureLand": c.one("anim")}
    area = Table({(f, a): v * units for (f, a), v in zones.items() if sam[f, a]})
    measured = [f for f in land if any(area[f, a] for a in activities)]
    for f in measured:
        for kind, group in farm.items():
            whole = sum(sam[f, a] for a in group)
            for a in group:
                if sam[f, a] and not area[f, a]:
                    area[f, a] = cover[f, kind] * units * sam[f, a] / whole
        if any(sam[f, a] and not area[f, a] for a in activities):
            for a in activities:  # land with an area for some users only: in value
                area.pop((f, a), None)
    c.add("actHa", measured)
    quantity, price = Table(), Table()
    for f, a in cells:
        quantity[f, a] = sam[f, a]
        if f in c.one("l"):
            quantity[f, a] = sam[f, a] * labour / wages
        elif area[f, a]:
            quantity[f, a] = area[f, a]
        price[f, a] = sam[f, a] / quantity[f, a]
        if f in measured:
            price[f, a] = max(0.001, min(5000.0, price[f, a]))
            quantity[f, a] = sam[f, a] / price[f, a]
    names = {n.lower(): n for n in c.one("is")}
    rate = Table()
    for f, a in cells:
        tax = names.get(f"t-{f[2:].lower()}")
        rate[a, f] = sam[tax, a] / sam[f, a] if tax else 0.0
    c.tax("tFac", rate, (activities, active), total=rate)
    for name, labels in (
        ("tfacMLab", None), ("tfacMLabA", activities), ("tfacMCap", None), ("tfacMlnd", None),
    ):  # fmt: skip
        c.hold(name, dict.fromkeys(labels, 1.0) if labels else 1.0)
    c.level("pxfac_preTax", {(f, a, ""): v for (f, a), v in price.items()})
    c.level("yield", {(f, a): c.base["xp"][a] / v for (f, a), v in quantity.items()})

    # the other nests, from their goods and factors
    xa, paf = c.base["xa"], c.base["paf"]
    goods = c.one("i")
    x, px = Table(quantity), Table()
    for f, a in cells:
        px[f, a] = price[f, a] * (1 + rate[a, f])
    for a in activities:
        for i in goods:
            if xa[i, a]:
                x[i, a], px[i, a] = xa[i, a], paf[i, a]
    nests = _production_nests(c)
    parents = c.one("fpPar")
    bottom = {*c.one("fpNestI"), *c.one("fp")}
    for a in activities:
        into = _leaves(nests[a], bottom)
        for parent in parents:
            inside = {leaf: v * x[leaf, a] for leaf in bottom if (v := into[leaf, parent]) and x[leaf, a]}  # fmt: skip
            whole = math.fsum(inside.values())
            if whole:
                value = math.fsum(v * px[leaf, a] for leaf, v in inside.items())
                x[parent, a], px[parent, a] = whole, value / whole
    live = table(x)
    flags = {(n, a, ""): 1.0 for n, a in live}
    c.level("xfac", {(n, a, ""): v for (n, a), v in live.items()})
    c.level("pxfac", {(n, a, ""): v for (n, a), v in px.items()})
    c.level("lambdaxfac", flags)
    c.add("flagXfac", list(flags))
    c.add("actFpNest", [n for n in c.one("fpNest") if any(live[n, a] for a in activities)])  # fmt: skip
    c.add("fpTop", (TOP,))
    substitution = c.bridge.settings.params["subselas"]
    additive = [n for n in parents if substitution.get(("additive", n), 0.0)]
    c.add("isAdditiveCes", additive)
    c.level("pxfacInd", {(n, a, ""): v for (n, a), v in px.items() if n in additive})
    special = {
        (a, n, v.lower()): value for (a, n, v), value in c.bridge.activity.items()
    }

    def tree(kinds: Labels, suffix: str = "") -> None:
        """The elasticities and the shares of one capital: the elasticity an activity has
        under the first of ``kinds``, else the one of the nest."""
        sigma = Table()
        for a in activities:
            for n in parents:
                own = [special[a, n, v] for v in kinds if (a, n, v) in special]
                other = substitution.get(("subsElas", n), 0.0)
                sigma[n, a, ""] = own[0] if own else other
        c.param(f"p_sigmaXFac{suffix}", sigma)
        c.param(
            f"p_alphaXfac{suffix}",
            {
                (child, parent, a, ""): live[child, a]
                * value
                / live[parent, a]
                * (px[child, a] / px[parent, a]) ** sigma[parent, a, ""]
                for a in activities
                for child, up in nests[a].items()
                for parent, value in up.items()
                if live[child, a] and live[parent, a]
            },
        )

    # with one capital its elasticities are the ones of the old (Base.inc:642)
    tree(("old",) if c.vintages else ("", "old"))
    if c.vintages:
        tree(("new",), NEW)
        for name in ("pxfac", "pxfacInd", "pxfac_preTax", "lambdaxfac"):
            c.level(f"{name}{NEW}", c.base[name])
        c.hold(f"chixFacV{NEW}", {"": 1.0})
        c.param("p_invElas", dict.fromkeys(activities, c.default("invElas0")))
        for name in ("rrat", "rrat1"):  # in the base year the old capital is all used
            c.level(name, dict.fromkeys(activities, 1.0))

    c.hold("chixFacFA", {k[:2]: 1.0 for k in flags})
    c.hold("chixFacF", dict.fromkeys(c.one("actFpNest"), 1.0))
    c.hold("chixFacA", dict.fromkeys(activities, 1.0))
    c.hold("chixFacV", {"": 1.0})
    for name in ("K", "KL", "FP", "NRG"):
        c.hold(f"chixFac{name}", 0.0)
    c.level("chixFacL", 0.0)
    groups = [(g, n) for g in c.one("aagr") for n in c.one("actFpNest")]
    c.hold("chixFacAgr", dict.fromkeys(groups, 1.0))
    xs = c.base["xs"]
    hectares = {a: sum(quantity[f, a] for f in measured) for a in activities}
    c.level(
        "yieldLnd",
        {
            a: sum(xs[i] for i in goods if c.base["x"][a, i]) / v
            for a, v in hectares.items()
            if v
        },
    )

    worth = {(f, a): price[f, a] * quantity[f, a] for f, a in cells}
    c.level("SectTot", whole := math.fsum(worth.values()))
    c.level(
        "SectShr",
        {
            g: math.fsum(
                v for (_, a), v in worth.items() if (g, a) in c.sets["mapAagr"]
            )
            / whole
            for g in c.one("aagr")
        },
    )
    income = math.fsum(px[f, a] * quantity[f, a] for f, a in cells)
    c.level("gdpfc", income)
    c.level("rgdpfc", income)
    c.level("pgdpfc", 1.0)
    for name, kind in (("FacLand", land), ("FacNatres", c.one("natres")), ("FacLab", c.one("l")), ("FacCap", c.one("cap"))):  # fmt: skip
        c.rates[name] = sum(rate[a, f] * v for (f, a), v in worth.items() if f in kind)


def _factor_supply(c: _Country) -> None:
    """The nests of the supply of the factors, by the institution that owns them."""
    given = c.bridge.settings
    activities, factors = c.one("a"), c.one("fp")
    nests = tuple(dict.fromkeys(n for _, n in given.params["fmnestpar"]))
    everything = (*nests, *activities)
    c.add("fmAll", everything)
    c.add("fmPar", nests)
    c.add("fmA", activities)
    parameter = given.params["fmnestpar"]
    links = given.params["fmnest"]  # (child, parent)
    additive = {n for n in nests if parameter.get(("additive", n), 0.0)}
    c.add("isAdditiveCet", [n for n in nests if n in additive])

    up: dict[str, set[str]] = defaultdict(set)
    down: dict[str, list[str]] = defaultdict(list)
    for child, parent in links:
        up[child].add(parent)
        down[parent].append(child)
    inner = {n for n in (*nests, *activities) if n not in factors}
    # the factors each node leads to: itself or its parent, one step further each time
    leads: dict[str, set[str]] = {n: {n} if n in factors else up[n] & set(factors) for n in everything}  # fmt: skip
    for n in inner:
        for parent in up[n]:
            leads[n] |= up[parent] & set(factors)
    nesting: dict[Labels, None] = {}
    for f in factors:
        if not any(child in inner for child in down[f]):
            nesting |= {(a, f, f): None for a in activities}
    for child, parent in links:
        for f in factors:
            if f in leads.get(parent, ()) and child in inner:
                nesting[child, parent, f] = None
        if parent in factors and child in nests:
            nesting[child, parent, parent] = None
    empty = [
        (n, f)
        for n in nests
        for f in up[n] & set(factors)
        if not any((k, n, f) in nesting for k in inner)
    ]
    for n, f in empty:
        for a in activities:
            if not any((a, m, f) in nesting for m in nests):
                nesting[a, n, f] = None
    c.add("fmNesting", list(nesting))
    children: dict[tuple[str, str], list[str]] = defaultdict(list)
    for child, parent, f in nesting:
        children[parent, f].append(child)

    active, owners = c.one("actFmp"), c.one("inst")
    quantity = {(f, a): v for (f, a, _), v in c.base["xfac"].items() if f in active}
    price = {(f, a): v for (f, a, _), v in c.base["pxfac_preTax"].items()}
    income = {f: math.fsum(v * price[k] for k, v in quantity.items() if k[0] == f) for f in active}  # fmt: skip
    owned = c.always("p_chiFac", {(o, f): c.sam[o, f] / income[f] for o in owners for f in active})  # fmt: skip
    supply, paid = Table(), Table()

    def fill(node: str, f: str) -> tuple[float, float]:
        if (node, f) in supply:
            return supply[node, f], paid[node, f]
        if (node, f) in children:
            kids = [fill(k, f) for k in children[node, f]]
            whole = math.fsum(q for q, _ in kids)
            worth = math.fsum(q * p for q, p in kids)
            found = (whole, worth / whole if whole else 0.0)
        else:
            part = math.fsum(owned[o, f] for o in owners)
            found = (quantity.get((f, node), 0.0) * part, price.get((f, node), 0.0))
        supply[node, f], paid[node, f] = found
        return found

    for f in active:
        fill(f, f)
    inside = {(n, f) for child, parent, f in nesting for n in (child, parent)}
    # old and new capital have no nest to share them out (inical.inc:1143)
    if c.vintages:
        inside = {k for k in inside if k[1] not in active or k[1] not in c.one("cap")}
    c.add("fmNestFmp", [k for k in inside if k[1] not in active or k[0] not in activities or supply[k]])  # fmt: skip
    total = {(n, f, "sumInst", ""): v for (n, f), v in supply.items() if v}
    c.level("xfmSup", total)
    c.level("pfmSup", {k: paid[k[:2]] for k in total})
    c.level("pfmSupD", {k: paid[k[:2]] for k in total if k[0] in additive})

    reached = {n: sum(1 for f in active for k in children.get((n, f), ()) if supply[k, f]) for n in nests}  # fmt: skip
    transform = {
        n: math.inf
        if reached[n] == 1 and n not in additive
        else parameter.get(("omegaCET", n), 0.0)
        for n in nests
    }
    c.param("p_omegaFmp", {(n, ""): v for n, v in transform.items()})
    c.param("p_epsFmp", {(n, ""): parameter.get(("factSupElas", n), 0.0) for n in nests})  # fmt: skip
    c.param(
        "p_epsFmA",
        {
            (a, f, ""): links.get((a, f), 0.0)
            for f in active
            for a in activities
            if transform[f] == 0
        },
    )
    c.always(
        "p_gammaFmp",
        {
            (child, f, "sumInst", ""): 1.0
            if math.isinf(transform[parent])
            else supply[child, f]
            / supply[parent, f]
            * (paid[parent, f] / paid[child, f]) ** transform[parent]
            for child, parent, f in nesting
            if f in active
            and supply[child, f]
            # old and new capital are not shared out by this nest
            and not (c.vintages and f in c.one("cap"))
        },
    )
    moves = {
        f
        for child, parent, f in nesting
        if f in active and child != f and math.isinf(transform[parent])
    }
    c.level("corrFac", dict.fromkeys(active, 1.0))
    c.fixed["corrFac"] = Table(
        {(f, y): 1.0 for f in active if f not in moves for y in c.years}
    )
    elastic = c.params["p_epsFmp"]
    c.hold(
        "atFmSup",
        {
            (f, "sumInst", ""): supply[f, f] / paid[f, f] ** elastic[f, ""]
            for f in active
            if c.vintages or f not in c.one("cap")  # inical.inc:1198
        },
    )
    for f in active:  # an owner supplies no labour of its own: the total has it
        if f in c.one("l"):
            for o in owners:
                for y in c.years[1:]:
                    c.fixed["atFmSup"][f, o, "", y] = 0.0
    c.level("atFmSup", c.base["atFmSup"] | {(f, "sumInst", ""): supply[f, f] / paid[f, f] ** elastic[f, ""] for f in active if f in c.one("cap")})  # fmt: skip
    ends = [(f, "sumInst") for f in active]
    c.hold("xfmSupUpdateFac", dict.fromkeys(ends, 1.0))
    c.rates["labour"] = sum(supply[f, f] for f in active if f in c.one("l"))


def _land_cover(c: _Country, cover: Table, carbon: Table) -> None:
    """Hectares by use, and the land each use can take."""
    units = c.scale["inScale"] * c.scale["usd"] * 1e-3
    measured, xfac = c.one("actHa"), c.base["xfac"]
    managed = {"cropLand": "crops", "pastureLand": "anim", "forest": "frs"}
    area = Table()
    for f in measured:
        for kind, users in managed.items():
            area[f, kind] = sum(xfac[f, a, ""] for a in c.one(users))
    used = [k for k in managed if measured]
    wild = [k for k in LAND_COVER if k not in used and k != "BuiltUpLand"]
    for f in measured:
        for kind in ("BuiltUpLand", *wild):
            area[f, kind] = cover[f, kind] * units
    c.add("lCovMng", used)
    c.add("lCovDrv", ("BuiltUpLand", *used))
    c.add("lCovUnMng", wild)
    c.level("lCovArea", area)
    free = [k for k in wild if k != "Otherland"]
    c.param(
        "lndTransMat",
        {
            (f, into, kind): ratio(area[f, kind], sum(area[f, k] for k in free))
            for f in measured
            for into in c.one("lCovDrv")
            for kind in free
        },
    )
    per_hectare = 1 / (units * 1e6)
    c.param(
        "carbCnt",
        {
            (f, kind): carbon[f, kind] * per_hectare / c.scale["reEscale"]
            for f in measured
            for kind in LAND_COVER
        },
    )


def _institutions(c: _Country) -> None:
    """Debt, income and savings of the household, the enterprises, the government and
    abroad."""
    sam, inst = c.sam, c.one("inst")
    (h,), (gov,), (entr,), (row,) = (c.one(n) for n in ("h", "gov", "entr", "row"))
    (debt,), (dtx,), (inv,), (ginv,) = (c.one(n) for n in ("debt", "dtx", "inv", "ginv"))  # fmt: skip
    lenders, abroad = c.one("instd"), c.one("instf")
    both = c.one("instfd")
    at_home, outside = c.default("debtintd0"), c.default("debtintf0")
    served = math.fsum(sam[i, debt] for i in lenders)
    stock = Table()
    for i in lenders:
        part = sam[i, debt] / served if served else 0.0
        stock[i] = part * c.default("debtstkd0") * c.scale["inScale"]
    for i in abroad:
        stock[i] = c.default("debtstkf0") * c.scale["inScale"]
    c.level("debtStk", stock)
    c.level("debtStkT", sum(stock.values()))
    interest = c.level("interest", at_home)[()]
    c.level("avgDebtInt", {i: at_home if i in lenders else outside for i in both})
    risk = c.hold("riskPrem", {i: 1.0 if i in lenders else outside / at_home for i in both})  # fmt: skip
    pay = c.level("debtPay", {i: sam[i, debt] for i in both})
    owed = c.level(
        "debtInterest", {i: stock[i] * c.base["avgDebtInt"][i] / 100 for i in both}
    )
    back = c.hold("rDebtStk", {i: ratio(sam[i, debt], stock[i]) - interest * risk[i] / 100 if stock[i] else 0.0 for i in both})  # fmt: skip
    c.hold("rDebtStkT", 1.0)
    principal = c.level("debtPrincipal", {i: back[i] * stock[i] for i in both})
    new = c.level("debtNew", {i: sam[debt, i] for i in both})
    c.level("debtNewT", sum(new.values()))
    c.fixed["debtPay"] = Table({(i, y): 0.0 for i in inst if not (principal[i] or owed[i]) for y in c.years[1:]})  # fmt: skip
    lent = math.fsum(sam[debt, i] for i in lenders)
    c.always("p_chiDebtNew", {i: sam[debt, i] / lent if i in lenders else 1.0 for i in both if i in abroad or sam[debt, i]})  # fmt: skip

    moved = c.level("transfers", {(i, j): sam[i, j] for i in inst for j in inst})
    given = c.level("totTr", {j: sum(moved[i, j] for i in inst) for j in inst})
    parts = {(i, j): moved[i, j] / given[j] for i in inst for j in inst if given[j]}
    parts = c.hold("chiTr", parts)
    c.fixed["transfers"] = Table({(i, j, y): 0.0 for i in inst for j in inst if not parts[i, j] for y in c.years[1:]})  # fmt: skip
    c.hold("rowtransfers", {i: moved[i, row] for i in inst})
    c.hold("YTaxRedist", 0.0)
    c.hold("tDr", 1.0)
    c.hold("chims", 1.0)
    c.level("chiSavGDebt", 1.0)

    yh = sum(sam[h, f] for f in c.one("actFp")) + sum(moved[h, i] for i in inst) + pay[h]  # fmt: skip
    c.level("yh", {h: yh})
    saved = sam[inv, h] + new[h]
    c.level("savh", {h: saved})
    pit = c.tax("tPIT", {h: sam[dtx, h] / yh}, ((h,),))[h]
    spend = yh * (1 - pit) - given[h]
    c.level("yhDsp", {h: spend})
    c.level("aps", {h: saved / spend})
    earned = sum(sam[entr, j] for j in c.one("is"))
    c.level("entrY", {entr: earned})
    tax = sam[dtx, entr]
    c.tax("tCIT", {entr: ratio(tax, earned)}, ((entr,),))
    kept = sam[inv, entr] + sam[ginv, entr] + sam[debt, entr]
    c.level("savEntr", {entr: kept})
    c.hold("apsEntr", {entr: ratio(kept, earned - tax - new[entr])})
    gdp = c.base["gdpmp"][()]
    out = {
        h: given[h] / yh,
        entr: ratio(given[entr], earned - tax - kept - new[entr]),
        gov: given[gov] / gdp,
        row: 0.0,
    }
    c.hold("chiTotTr", out)
    c.hold("chiTaxRedist", {i: 1.0 if i == h else 0.0 for i in inst})

    direct = sam[dtx, gov]
    received = sum(sam[gov, j] for j in c.one("is")) - sam[gov, debt]
    c.level("gtax", direct)
    c.level("ygov", received)
    c.hold("dgovtax", direct / received)
    yf = c.base["yf"]
    primary = received - direct - given[gov] - yf[gov] - yf[ginv]
    fiscal = primary - sum(owed.values())
    c.level("primaryBalance", primary)
    c.level("fiscalBalance", fiscal)
    for name in ("govBalance", "rgovBalance"):
        c.level(name, fiscal - sum(principal.values()))
    c.level("ygPit", {h: pit * yh})
    c.level("ygCit", {entr: tax})
    c.rates |= {"Pit": pit * yh, "Cit": tax}
    revenue = c.level("yg", {g: c.rates.get(g, 0.0) for g in REVENUES})
    c.level("ygTot", sum(revenue.values()))
    foreign = sam[inv, row] + sam[debt, row]
    c.level("savf", foreign)
    c.level("savfGDP", foreign / gdp)
    c.fixed["savfGDP"] = Table({(y,): foreign / gdp for y in c.years[1:]})

    # the fund that lends the savings
    c.level("pindh", {h: 1.0})
    for name in ("FundPrice", "FundPriceD"):
        c.level(name, 1.0)
    funds = saved + kept
    c.level("FundT", funds)
    borrowed = c.level("FundF", sum(new[i] for i in abroad))[()]
    public = c.level("FundG", sum(new[i] for i in lenders))[()]
    c.level("FundP", funds - public)
    c.hold("chiFundG", 1.0)
    own = c.bridge.settings.params["hohpar"]
    c.param("p_omegaSav", {h: own.get((h, "omegaSav0", ""), 0.0) or c.default("omegaSav0")})  # fmt: skip
    c.param("p_omegaSavEntr", {entr: c.default("omegaSavEntr0")})
    c.always("p_omegaFund", c.default("omegaFund0"))
    c.always("p_aSav", {h: saved / spend})
    c.always("p_aSavEntr", {entr: ratio(kept, earned - tax)})
    c.always("p_aFundG", public / funds + 1e-8)
    sigma = c.param("p_sigmaFint", c.default("sigmaFInt0"))[()]
    ratio_ = c.level("debtGDP", c.base["debtStkT"][()] / gdp + 1e-6)[()]
    room = 1 + ncp_vu_pow(0.0, -(sigmoid((ratio_ - 0.5) * 4) - 0.5) * 2, 1e-4)
    if borrowed:
        price = interest * sum(risk[i] for i in abroad)
        c.param("p_gammaFundF", {T0: borrowed / (price**sigma * room)})
    else:
        c.param("p_gammaFundF", {})


def _final_demand(c: _Country) -> None:
    """The nests of what the household, the government and investment buy."""
    given, sam = c.bridge.settings, c.sam
    owners, goods, final = c.one("oa"), c.one("i"), c.one("f")
    nests = ("top", *dict.fromkeys(k for _, k in given.params["mapknestshr"]))
    links = {k: v for k, v in given.params["mapknestshr"].items() if v}
    top = [k for k in nests if not any(child == k for child, _ in links)]
    c.add("kNest", nests)
    c.add("topKNest", top)
    c.add("map_i_knest", [k for k in links if k[0] in goods])
    paf = Table({(i, o): (1 + c.base["tPaf"][i, o]) * c.base["pa"][i] for i in goods for o in owners})  # fmt: skip
    yf = c.level("yf", {o: math.fsum(sam[i, o] for i in goods) for o in owners})
    c.always("p_yf0", yf)
    c.level("xfd", yf)
    c.level("pf", dict.fromkeys(owners, 1.0))
    none = [o for o in owners if not yf[o]]
    c.fixed["xfd"] = Table({(o, y): 0.0 for o in none for y in c.years})
    c.fixed["yf"] = Table({(o, y): 0.0 for o in none for y in c.years[1:]})
    c.fixed["pf"] = Table({(o, y): 1.0 for o in none for y in c.years[1:]})

    amount = Table()

    def fill(owner: str, nest: str) -> float:
        if (owner, nest) not in amount:
            amount[owner, nest] = math.fsum(
                part * (sam[child, owner] if child in goods else fill(owner, child))
                for (child, parent), part in links.items()
                if parent == nest
            )
        return amount[owner, nest]

    for owner in owners:
        for nest in nests:
            fill(owner, nest)
    xak = c.level("xak", amount)
    live = list(xak)
    c.level("pxak", dict.fromkeys(((o, k) for o in owners for k in nests), 1.0))
    part = c.level("xakShr", {(o, k): v / yf[o] for (o, k), v in xak.items() if k in top})  # fmt: skip
    c.add("akFact", list(part))
    c.add("xakAct", live)
    c.add("consCont", [(o, k) for o, k in live if any(child == k for child, _ in links)])  # fmt: skip
    inner = given.params["sigmacnest0"]
    own = given.params["othpar"]
    sigma = Table({(o, k): own.get((o, k), 0.0) or inner.get((k,), 0.0) for o in owners for k in nests})  # fmt: skip
    sigma = Table({k: 1.01 if v == 1 else v for k, v in sigma.items()})
    c.param("p_sigmaC", sigma)
    c.always(
        "p_af",
        {
            (o, i, k): sam[i, o] * v / paf[i, o] / xak[o, k] * paf[i, o] ** sigma[o, k]
            for (i, k), v in links.items()
            if i in goods
            for o in owners
            if xak[o, k]
        },
    )
    c.always(
        "p_afk",
        {
            (o, k, parent): xak[o, k] / xak[o, parent]
            for (k, parent) in links
            if k not in goods
            for o in owners
            if xak[o, k]
        },
    )
    known = [(o, i, k) for i, k in links if i in goods for o in owners if c.base["xa"][i, o]]  # fmt: skip
    c.hold("lambdaOa", dict.fromkeys(known, 1.0))
    c.hold("lambdaNRG", 0.0)
    fixed = {f: own.get((f, "sigmaf0"), 0.0) or c.default("sigmaf0") for f in final}
    c.param("p_sigmaF", {f: 1.01 if v == 1 else v for f, v in fixed.items()})
    akf = {(f, k): v / yf[f] for (f, k), v in xak.items() if f in final and k in top}

    (h,) = c.one("h")
    people = c.base["pop"]["pTotl"]
    c.param("p_hpop0", {h: people})
    c.level("hpop", {h: people})
    shares = {k: part[h, k] for k in top}
    income, price = (
        {k: found.get(k, 0.0) or c.default(name) for k in top}
        for found, name in (
            (c.bridge.income_elasticity, "incElas0"),
            (c.bridge.price_elasticity, "prcElas0"),
        )
    )
    expand, substitute = fit_cde(shares, income, price)
    c.hold("eh", {(h, k): expand.get(k, 0.0) for k in top})
    c.hold("bh", {(h, k): substitute.get(k, 0.0) for k in top})
    per_head = yf[h] / people
    whole = math.fsum(shares[k] / substitute[k] for k in substitute)
    weight = {k: shares[k] / b / whole for k, b in substitute.items()}
    akf |= {(h, k): weight[k] * per_head**b for k, b in substitute.items()}
    c.always("p_akf", akf)
    # b * akf * (income per head)**-b
    spent = c.level("cdeInt", {(h, k): b * weight[k] for k, b in substitute.items()})
    c.level("consScale", {h: math.fsum(spent.values())})
    c.level("uh", {h: 1.0})
    c.level("mmuh", {h: yf[h]})
    c.param("p_pafini", {(i, h): paf[i, h] for i in goods if sam[i, h]})
    c.param("p_pfini", {h: math.fsum(xak[h, k] for k in top)})


def _macro(c: _Country) -> None:
    """GDP, capital and its return."""
    base = c.base
    gdp = base["gdpmp"][()]
    for name in ("pgdpmp", "cpi", "trent", "trentAvg"):
        c.level(name, 1.0)
    c.level("walras", 0.0)
    owners, yf = c.one("oa"), base["yf"]
    c.level("rshrGDP", {o: yf[o] / gdp for o in owners})
    c.level("nshrGDP", {o: yf[o] / gdp for o in owners})
    parts = {n: yf[o] / gdp for o, n in c.sets["mapn"]}
    parts["expo"] = base["rTotExp"][()] / gdp
    parts["impo"] = -base["rtotimp"][()] / gdp
    c.level("GdpCompShr", parts)
    c.level("botGDP", base["bot"][()] / gdp)

    (cap,) = c.one("cap")
    (inv,), (ginv,) = c.one("inv"), c.one("ginv")
    activities = c.one("a")
    rate = c.default("depr0")
    own = {a: v for (a, what, _), v in c.bridge.activity.items() if what == "depr"}
    c.hold("deprA", {a: own.get(a, 0.0) or rate for a in activities})
    c.level("depr", rate)
    stock = c.level("kstock", c.default("capoutRate0") * gdp)[()]
    income = c.level("kapy", base["facty"][cap])[()]
    c.level("kaps", math.fsum(base["xfac"][cap, a, ""] for a in activities))
    c.level("ror", income / stock)
    returns = c.level("rorc", 1.0 / base["pf"][inv] - rate)[()]
    public = c.default("PhiPcInv0")
    c.always("p_phiPcInv", {inv: public})
    c.always("p_chiRor", 1.0)
    c.param("p_nonProdInv", {})
    invested = c.level("prodInv", yf[inv] + public * yf[ginv])[()]
    grown = c.level("kstocke", (1 - rate) * stock + invested)[()]
    c.level("grK", invested / stock - rate)
    elastic = c.hold("epsRoRE", c.default("epsRorE0"))[()]
    c.hold("epsRoR", c.default("epsRor0"))
    c.level("rore", returns * (grown / stock) ** elastic)
    c.level("oldCap", {a: base["xfac"][cap, a, ""] * (1 - rate) for a in c.one("aact")})
    c.level("unemp", base["pop"]["P1564"] - c.rates["labour"])


def _emissions(c: _Country, found: Emissions) -> None:
    """Emissions per unit of what is burned, used or produced."""
    base = c.base
    weight = c.param("p_emiConv", {(g, "GHGs"): 1.0 for g in GASES[:3]} | {("PM2_5", "PMTF"): 1.0})  # fmt: skip
    warming = math.fsum(v for (g, *_), v in (found.bought | found.output).items() if weight[g, "GHGs"])  # fmt: skip
    size = 1e2 / warming / c.default("escale") if found.has_inventory and warming else 1.0  # fmt: skip
    c.scale["reEscale"] = 1 / size
    factors, agents = c.one("actFp"), c.one("aa")
    comm = c.level("emiComm", {k: v * size / 1000 for k, v in found.bought.items() if k[1] not in factors})  # fmt: skip
    fact = c.level("emiFact", {k: v * size / 1000 for k, v in found.bought.items() if k[1] in factors})  # fmt: skip
    out = c.level("emiXP", {k: v * size / 1000 for k, v in found.output.items()})
    burnt = {i for _, i, _ in comm}
    c.add("emSrc", [i for i in c.one("i") if i in burnt])
    c.add("emiCommFlag", list(comm))
    by_agent: dict[Labels, list[float]] = defaultdict(list)
    for (gas, *_, agent), value in (*comm.items(), *fact.items(), *out.items()):
        by_agent[gas, agent].append(value)
    sector = c.level("emiSecA", {k: math.fsum(v) for k, v in by_agent.items()})
    c.add("emiFlag", list(sector))
    gases = c.one("em")
    total = c.level("emiTot", {g: math.fsum(v for (e, _), v in sector.items() if e == g) for g in gases})  # fmt: skip
    kinds = c.one("pollType")
    all_ = c.level("emiGHG", {k: sum(weight[g, k] * total[g] for g in gases) for k in kinds})  # fmt: skip
    gdp = base["gdpmp"][()]
    c.level("emiInt", {k: v / gdp for (k,), v in all_.items()})
    c.param("p_ghgInvAlloc", found.shares)
    held: dict[Labels, list[float]] = defaultdict(list)
    for (i, gas, source, agent), v in found.shares.items():
        flow = out[gas, agent] if source == "EmiXP" else comm[gas, source, agent] + fact[gas, source, agent]  # fmt: skip
        held[i, gas].append(v * flow)
    c.level("emiInv", {k: math.fsum(v) for k, v in held.items()})
    c.param("p_rhoEmi", {k: v / base["xa"][k[1:]] for k, v in comm.items()})
    c.param("p_rhoEmiFac", {k: v / base["xfac"][(*k[1:], "")] for k, v in fact.items()})
    c.param("p_rhoEmiXP", {k: v / base["xp"][k[1]] for k, v in out.items()})
    green = GASES
    c.param("p_phiEmi", {k: 1.0 for k in comm if k[0] in green})
    c.param("p_phiEmiFac", {k: 1.0 for k in fact if k[0] in green})
    activities = c.one("a")
    in_activity = [k for k in sector if k[1] in activities]
    c.always("p_phiEmiXP", {k: 1.0 for k in in_activity if k[0] in green})
    c.hold("chiEmi", dict.fromkeys(comm, 1.0))
    c.hold("chiEmiFac", dict.fromkeys(fact, 1.0))
    c.hold("chiEmiXP", dict.fromkeys(in_activity, 1.0))
    c.hold("emical", 1.0)
    c.tax("tEmi", dict.fromkeys(sector, 0.0), (gases, agents), total=sector)
    xat = base["xat"]
    c.level("nrgInt", sum(xat[i] for i in c.one("e")) / gdp)
    c.level("elyInt", sum(xat[i] for i in c.one("iElec")) / gdp)


def _switches(c: _Country) -> None:
    """The options of the run: no damages, no endogenous technology."""
    for name in ("ifVint", "ifVintUpdate"):
        c.param(name, float(c.vintages))
    off = (
        "ifEnTech", "ifDmg", "ifAirPollDmg", "ifDelSt", "ifFiscalResp",
        "ifForwardLooking", "isShortRun", "hasEmiT",
    )  # fmt: skip
    for name in off:
        c.param(name, 0.0)
    c.param("ifRowTransfersPop", 1.0)
    c.param("capAccClosure", SAVF_EXO_REL)
    c.param("defPar", {(k,): v for k, v in c.bridge.default.items()})
    c.add("addCest", ())
    c.add("fpParTc", ())
    c.add("map_adpInv", ())
    for name, value in c.scale.items():
        c.param(name, value)


def _land_data(path: Path, c: _Country) -> tuple[Table, Table, Table]:
    """Hectares by zone and activity, by zone and cover, and carbon by hectare."""
    data = read_gdx(path)
    given, region = c.bridge.settings, c.bridge.region.lower()
    into = {a.lower(): b for a, b in given.sets["mapis"]}
    users: dict[str, list[str]] = defaultdict(list)
    for code, account in given.sets["mapagtap"]:
        users[code.lower()].append(into[account.lower()])
    zones = {f"{f[2:].lower()}": f for f in c.one("lnd")}
    kinds: dict[str, str] = {k.lower(): k for k in LAND_COVER}
    used, cover, carbon = Table(), Table(), Table()
    for (where, zone, what), v in read_parameter_values(data, "p_land").items():
        if where.lower() == region and zone.lower() in zones:
            f = zones[zone.lower()]
            if what.lower() in kinds:
                cover[f, kinds[what.lower()]] = v
            for a in users.get(what.lower(), ()):
                used[f, a] += v
    for (where, zone, what), v in read_parameter_values(data, "p_carb").items():
        if where.lower() == region and zone.lower() in zones and what.lower() in kinds:
            f, kind = zones[zone.lower()], kinds[what.lower()]
            if cover[f, kind]:
                carbon[f, kind] = v * 1000
    return used, cover, carbon


def calibrate_country(
    bridge: Bridge,
    gtap: Path,
    inventories: Path,
    last_year: int = LAST_YEAR,
    waste: str = WASTE_SECTORS[0],
    vintages: bool = False,
) -> MANAGEData:
    """The base year and the closure of MANAGE for the country of ``bridge``, to
    ``last_year``. ``gtap`` is the GTAP database (land and emissions) and ``inventories``
    the national inventories of emissions (``ghg.gdx``), whose waste is put in the GTAP sector
    ``waste``. ``vintages``: old and new capital."""
    if not BASE_YEAR < last_year <= LAST_PROJECTED:
        raise ValueError(
            f"last_year = {last_year}: from {BASE_YEAR + 1} to {LAST_PROJECTED} expected"
        )
    c = _Country(
        bridge, tuple(str(y) for y in range(BASE_YEAR, last_year + 1)), vintages
    )
    _accounts(c)
    given = bridge.settings
    into = {a.lower(): b for a, b in given.sets["mapis"]}
    codes = []
    for name in ("mapagtap", "mapcgtap"):
        by_code: dict[str, list[str]] = defaultdict(list)
        for code, account in given.sets[name]:
            by_code[code.lower()].append(into[account.lower()])
        codes.append({k: tuple(v) for k, v in by_code.items()})
    found = country_emissions(
        gtap, inventories, bridge.region, c.sam,
        {n: c.one(n) for n in ("a", "i", "h", "gov", "lnd", "cap")}, *codes,
        year=BASE_YEAR, waste=waste,
    )  # fmt: skip
    goods, (row,) = c.one("i"), c.one("row")
    gdp = math.fsum(c.sam[i, o] for i in goods for o in (*c.one("oa"), row))
    gdp -= math.fsum(c.sam[row, i] for i in goods)
    c.level("gdpmp", gdp)
    c.level("rgdpmp", gdp)
    people = {a: v for (a, y), v in bridge.population.items() if y == T0}
    working = next(v for a, v in people.items() if a.upper() == "P1564")
    labour = working * c.default("pscale") / c.scale["reScale"] * 2 / 3
    zones, cover, carbon = _land_data(gtap, c)
    _production_and_trade(c, found.energy)
    _factors(c, labour, zones, cover)
    _factor_supply(c)
    c.level("pop", {"pTotl": sum(people.values()) * c.default("pscale") / c.scale["reScale"]})  # fmt: skip
    _final_demand(c)
    _institutions(c)
    _paths(c)
    _macro(c)
    _emissions(c, found)
    _land_cover(c, cover, carbon)
    _switches(c)
    units = c.scale["inScale"] * 1e3
    c.param("mtoe", {k: v * units for k, v in found.energy.items()})
    return MANAGEData(
        sets=c.sets,
        params={k: dict(v) for k, v in c.params.items()},
        base={k: dict(v) for k, v in c.base.items()},
        fixed={k: dict(v) for k, v in c.fixed.items()},
        scale=c.scale,
        years=c.years,
    )
