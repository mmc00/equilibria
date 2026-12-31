"""Your own path of GDP, population and depreciation for MANAGE's baseline.

GAMS reads GDP and population from its data and calibrates each year on them
(``inical.inc``). ``project`` replaces the growth rates of the years you name and works out
again everything GAMS derives from the two paths: the GDP target, the population by age group,
the birth and survival rates, and the growth per head. Nothing else in the calibration
depends on them.

Depreciation is not in the data: upstream writes 4 % for every country, which is the rate
GTAP assumes (``gtapSamV6.gms:1660``), and capital in 2014 is GTAP's depreciation over that
rate. So another rate from the start also changes the capital of 2014 and its returns; a
rate that changes later does not.

What the recorded baseline *found*, the labour productivity and the emissions of each year,
belongs to its own path, so projected data have neither until ``from_baseline`` reads them
from a baseline you ran. The energy projections of the bridge file, which these runs do not
use, stay as GAMS wrote them.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from equilibria.templates.manage.data import MANAGEData

BASE_YEAR = "2014"
Growth = Mapping[Any, float]
Years = tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class Projection:
    """What the data have in the place of GAMS's paths. ``gdp`` is percent growth by
    year; ``population`` the same by ``(year, age group)``; ``productivity`` and ``ghgs``
    the levels a baseline on these paths found. ``rate`` is the depreciation from the base
    year on, in percent; ``depreciation`` the one of a ``(year, activity)``, with ``""``
    for the average of the year."""

    gdp: Years = ()
    population: tuple[tuple[tuple[str, str], float], ...] = ()
    productivity: Years = ()
    ghgs: Years = ()
    rate: float | None = None
    depreciation: tuple[tuple[tuple[str, str], float], ...] = ()

    def given(self) -> Projection:
        """What the user gave, without what a baseline found."""
        return replace(self, productivity=(), ghgs=())


def _ages(data: MANAGEData) -> tuple[str, ...]:
    """GAMS's age groups, in its order: the first one gets the birth rate."""
    return tuple(a for (a,) in _find(data.sets, "age"))


def _find(names: Mapping[str, Any], name: str) -> Any:
    return next(v for k, v in names.items() if k.lower() == name.lower())


def _rate(what: str, year: Any, value: Any) -> float:
    pct = float(value)
    if not math.isfinite(pct) or pct <= -100:
        raise ValueError(f"{what}: {year}: {value}: growth in percent expected (3.5)")
    return pct


def _depreciation(what: str, value: Any) -> float:
    pct = float(value)
    if not 0 < pct < 100:
        raise ValueError(f"{what}: {value}: percent a year expected (5.0)")
    return pct


def _year(what: str, year: Any, data: MANAGEData) -> str:
    y = str(year)
    if y not in data.years[1:]:
        raise ValueError(
            f"{what}: {year} is not a year these data solve "
            f"({data.years[1]} to {data.years[-1]})"
        )
    return y


def project(
    data: MANAGEData,
    *,
    gdp_growth: Growth | None = None,
    population_growth: Mapping[Any, float | Mapping[str, float]] | None = None,
    depreciation: float | Mapping[Any, float | Mapping[str, float]] | None = None,
) -> MANAGEData:
    """``data`` with your growth of real GDP and of population, and your depreciation, in
    percent by year::

        project(data, gdp_growth={2016: 5.0, 2017: 4.0},
                population_growth={2016: 2.0, 2017: {"PLT15": 1.0, "P1564": 3.0}})

    A year (or an age group) you do not name keeps its own rate. The population is a
    rate for everyone or one per age group: ``PLT15`` (under 15), ``P1564`` (15 to 64, who
    are the labour supply) and ``P65UP``.

    ``depreciation=5.0`` is the average rate of every year, 2014 included: the capital of
    2014 is worked out again (GTAP's depreciation over the rate), and the activities keep
    their proportions. ``depreciation={2020: 5.0, 2021: {"a-ely": 8.0}}`` changes those
    years only, all activities or the ones you name, and leaves the capital of 2014.

    A policy on these data needs their own
    baseline: ``policy_exercise(..., baseline=bau)``."""
    ages = _ages(data)
    old = data.projection or Projection()
    gdp, people = dict(old.gdp), dict(old.population)
    for year, value in dict(gdp_growth if gdp_growth is not None else {}).items():
        gdp[_year("gdp_growth", year, data)] = _rate("gdp_growth", year, value)
    what = "population_growth"
    given = dict(population_growth if population_growth is not None else {})
    for year, value in given.items():
        y = _year(what, year, data)
        by_age = value if isinstance(value, Mapping) else dict.fromkeys(ages, value)
        if unknown := sorted(set(by_age) - set(ages)):
            raise ValueError(
                f"{what}: {year}: no age group {', '.join(unknown)}; "
                f"they are {', '.join(ages)}"
            )
        for age, pct in by_age.items():
            people[y, age] = _rate(what, f"{year}, {age}", pct)
    rate, worn = old.rate, dict(old.depreciation)
    what = "depreciation"
    if isinstance(depreciation, Mapping):
        activities = {a for a, _ in _find(data.fixed, "deprA")}
        for year, value in depreciation.items():
            y = _year(what, year, data)
            if not isinstance(value, Mapping):
                worn = {k: v for k, v in worn.items() if k[0] != y}
                value = {"": value}
            elif unknown := sorted(set(value) - activities):
                raise ValueError(f"{what}: {year}: no activity {', '.join(unknown)}")
            for a, pct in value.items():
                worn[y, a] = _depreciation(f"{what}, {year}", pct)
    elif depreciation is not None:
        rate = _depreciation(what, depreciation)
    if not gdp and not people and not worn and rate is None:
        raise ValueError("project: give gdp_growth, population_growth or depreciation")
    new = Projection(
        tuple(sorted(gdp.items())),
        tuple(sorted(people.items())),
        rate=rate,
        depreciation=tuple(sorted(worn.items())),
    )
    return apply(replace(data, projection=None), new)


def apply(data: MANAGEData, p: Projection) -> MANAGEData:
    """``data`` (as loaded) on the paths of ``p``."""
    params = {k: dict(v) for k, v in data.params.items()}
    fixed = {k: dict(v) for k, v in data.fixed.items()}
    ages, years = _ages(data), data.years
    gdp, people = dict(p.gdp), dict(p.population)

    rate, level = _find(params, "p_GDPProj"), _find(params, "p_GDP")
    for y, pct in gdp.items():
        rate[(y,)] = pct
    first = min(gdp, default=None)
    for before, y in pairwise(years):
        if first is not None and y >= first:
            level[(y,)] = (1 + rate[(y,)] / 100) * level[(before,)]
            _find(fixed, "rgdpmp")[(y,)] = level[(y,)]

    by_age, by_cohort = _find(params, "p_popAge0"), _find(params, "p_popT")
    was = dict(by_age)
    first = min((y for y, _ in people), default=None)
    birth, survival = _find(fixed, "brateU"), _find(fixed, "drate")
    for before, y in pairwise(years):
        if first is None or y < first:
            continue
        for a in ages:
            own = was[(y, a)] / was[(before, a)]
            pct = people.get((y, a))
            grown = own if pct is None else 1 + pct / 100
            by_age[(y, a)] = by_age[(before, a)] * grown
        for c, t in [k for k in by_cohort if k[1] == y]:
            members = [a for a, into in _find(data.sets, "mapage") if into == c]
            by_cohort[(c, t)] = sum(by_age[(y, a)] for a in members)
        # inical.inc:1229-1233: the first group from last year's working age, each
        # other one from last year's group before it
        working = next(k for k in by_cohort if k[0].lower() == "p1564")[0]
        birth[(y,)] = by_age[(y, ages[0])] / by_cohort[(working, before)]
        for younger, a in pairwise(ages):
            survival[(a, y)] = by_age[(y, a)] / by_age[(before, younger)]

    if gdp or people:
        _per_head(params, years, ages)
    base = {k: dict(v) for k, v in data.base.items()}
    average = _find(base, "depr")[()]
    if p.rate is not None:
        _other_capital(params, base, fixed, p.rate / 100)
        average = p.rate / 100
    worn = _find(fixed, "deprA")
    for (y, a), pct in p.depreciation:  # "", the average, comes first in its year
        for key in [k for k in worn if k[1] == y and a in ("", k[0])]:
            worn[key] = pct / 100 if a else worn[key] * (pct / 100 / average)
    return replace(
        data, params=params, base=base, fixed=fixed, projection=p,
        productivity=dict(p.productivity), ghgs=dict(p.ghgs),
    )  # fmt: skip


def _other_capital(params: Any, base: Any, fixed: Any, rate: float) -> None:
    """The base year at an average depreciation of ``rate``: GTAP gives depreciation, so
    capital is that over the rate (``gtapSamV6.gms:1668``), and the returns follow
    (``inical.inc:1243-1261``, ``:1790-1800``, ``:2205``)."""
    level = lambda name: _find(base, name)  # noqa: E731
    old = level("depr")[()]
    for cells in (level("deprA"), _find(fixed, "deprA")):
        for k in cells:
            cells[k] *= rate / old
    capital = level("kstock")[()] * old / rate
    level("kstock")[()] = capital
    stock = _find(fixed, "kstock")
    for k in stock:
        if k[-1] == BASE_YEAR:
            stock[k] = capital
    level("depr")[()] = rate
    invested = level("prodInv")[()]
    level("kstocke")[()] = (1 - rate) * capital + invested
    level("grK")[()] = invested / capital - rate
    level("ror")[()] *= rate / old
    level("rorc")[()] += old - rate
    grown = level("kstocke")[()] / capital
    level("rore")[()] = level("rorc")[()] * grown ** level("epsRoRE")[()]
    default = _find(params, "defPar")
    default[("capoutRate0",)] *= old / rate
    default[("depr0",)] = rate


def _per_head(params: Any, years: Iterable[str], ages: tuple[str, ...]) -> None:
    """GDP per head and its growth (``inical.inc:899-912``)."""
    gdp, by_age = _find(params, "p_GDP"), _find(params, "p_popAge0")
    head = {y: gdp[(y,)] / sum(by_age[(y, a)] for a in ages) for y in years}
    per_head, pct = _find(params, "p_GDPpc"), _find(params, "p_GDPpcProj")
    planned = _find(params, "p_ggdppcT")
    for y, value in head.items():
        per_head[(y,)] = value
    for before, y in pairwise(years):
        pct[(y,)] = head[y] / head[before] * 100 - 100
        planned[(y,)] = pct[(y,)] * 0.01


def from_baseline(data: MANAGEData, baseline: Any, last: str | int) -> Projection:
    """The projection of ``data`` with the productivity and the emissions that
    ``baseline``, a run exercise on the same data, found to ``last``."""
    baseline.require_solved()
    own = baseline.template.data()
    mine = (data.projection or Projection()).given()
    if (own.path, (own.projection or Projection()).given()) != (data.path, mine):
        raise ValueError("baseline: it was run on other data than this exercise")
    if own.gdp_free or own.ghg_path or baseline.shock or baseline.template.held():
        raise ValueError("baseline: a run of manage_years with no policy is needed")
    model = baseline.model
    solved = model.periods[1:]
    if str(last) not in solved:
        raise ValueError(
            f"baseline: it goes to {solved[-1]} and the exercise to {last}; run it "
            f"with manage_years({last})"
        )
    from equilibria.templates.manage.data import GHGS

    return replace(
        mine,
        productivity=tuple((y, model.value("chixFacL", (), y)) for y in solved),
        ghgs=tuple((y, model.value("emiGHG", (GHGS,), y)) for y in solved),
    )


__all__ = ["Projection", "apply", "from_baseline", "project"]
