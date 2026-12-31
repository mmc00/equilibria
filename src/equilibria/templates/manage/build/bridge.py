"""What MANAGE knows of a country beside its SAM: the "bridge file" of the World Bank.

The bridge workbook has two kinds of content. The sets, the nests and the elasticities are
the same for every country: they are read from one file (:class:`Settings`). The rest is of
the country, and is computed here as ``gtapSamV6.gms`` does (:func:`bridge`): its SAM in
the model's labels, its debt, capital stock, physical production, household elasticities,
population and growth of GDP. The sheets the model does not read are left out.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from equilibria.babel.gdx.reader import (
    get_parameters,
    get_sets,
    read_gdx,
    read_parameter_values,
    read_set_elements,
)
from equilibria.sam_tools.gtap import (
    EXPORTS,
    GOVERNMENT,
    HOUSEHOLD,
    IMPORTS,
    INCOME,
    INVESTMENT,
    OUTPUT,
    SALES,
    WORLD,
    GTAPDatabase,
)
from equilibria.templates.manage.build.sam import (
    DEBT,
    ENTERPRISE,
    Account,
    Flows,
    ForeignDebt,
    SAMOptions,
)

Cells = dict[tuple[str, ...], float]

BASE_YEAR = 2014
LAST_PROJECTED = 2100  # of the population
DEPRECIATION = 0.04  # GTAP's, the one its depreciation (VDEP) is computed with
DEFAULT_GROWTH = 2.0  # percent, for a country with no projection of GDP
_LABELS = {
    SALES: "t-stx",
    OUTPUT: "t-prodtax",
    INCOME: "t-dirtax",
    IMPORTS: "t-imp",
    EXPORTS: "t-exp",
    HOUSEHOLD: "h-hhold",
    GOVERNMENT: "g-govt",
    ENTERPRISE: "e-ent",
    INVESTMENT: "i-cgds",
    WORLD: "w-ww_world",
    DEBT: "debt",
}
_KINDS = {"ACT": "a", "COM": "c", "FAC": "f"}


@dataclass(frozen=True)
class Settings:
    """The part of the bridge file that is the same for every country. Names of symbols
    are in lower case; the labels keep the case of the file."""

    sets: Mapping[str, tuple[tuple[str, ...], ...]]
    params: Mapping[str, Cells]

    def members(self, name: str) -> tuple[str, ...]:
        """The elements of a set of one dimension, in the order of the file."""
        return tuple(e for (e,) in self.sets[name])


@cache
def read_settings(path: Path) -> Settings:
    """The settings in ``path``: the bridge template of the World Bank, as GDX."""
    data = read_gdx(path)
    return Settings(
        {
            s["name"].lower(): tuple(read_set_elements(data, s["name"]))
            for s in get_sets(data)
        },
        {
            p["name"].lower(): read_parameter_values(data, p["name"])
            for p in get_parameters(data)
        },
    )


@dataclass(frozen=True)
class Bridge:
    """The bridge file of a country (millions of dollars, thousands of people)."""

    region: str
    settings: Settings
    sam: Cells  # (receiver, payer), in the labels of the model
    default: Mapping[str, float]  # defPar, names in lower case
    activity: Cells  # actPar
    income_elasticity: Mapping[str, float]  # by nest of the household's demand
    price_elasticity: Mapping[str, float]
    growth: Mapping[str, float]  # of real GDP, percent, by year
    population: Cells  # (age, year)


def _label(account: Account) -> str:
    if account in _LABELS:
        return _LABELS[account]
    kind, name = account
    if kind == "TAX":  # "factor tech_aspros"
        return f"t-{name.removeprefix('factor ')}"
    return f"{_KINDS[kind]}-{name}"


def model_sam(flows: Flows, settings: Settings) -> Cells:
    """``flows`` in the labels of the model (``mapis``)."""
    into = {a.lower(): b for a, b in settings.sets["mapis"]}
    out: Cells = defaultdict(float)
    for accounts, value in flows.items():
        labels = [_label(account) for account in accounts]
        for label in labels:
            if f"{label}_0".lower() not in into:
                raise ValueError(f"MANAGE has no account for {label}")
        row, col = (into[f"{label}_0".lower()] for label in labels)
        out[row, col] += value
    return dict(out)


def _gdp(flows: Flows) -> float:
    final = {HOUSEHOLD, GOVERNMENT, INVESTMENT, WORLD}
    return sum(
        v for (row, col), v in flows.items() if row[0] == "COM" and col in final
    ) - sum(v for (row, col), v in flows.items() if row == WORLD and col[0] == "COM")


def _read(path: Path, name: str) -> Cells:
    return read_parameter_values(read_gdx(path), name)


def cde_parameters(path: Path, region: str) -> dict[str, tuple[float, float]]:
    """Substitution and expansion parameters of ``region`` by product (``cde.csv``)."""
    with path.open(encoding="utf-8") as f:
        found = {
            r["product"]: (float(r["subp"]), float(r["incp"]))
            for r in csv.DictReader(f)
            if r["region"].lower() == region.lower()
        }
    if not found:
        raise ValueError(f"{path}: no demand parameters for {region}")
    return found


def household_elasticities(
    flows: Flows, settings: Settings, cde: Mapping[str, tuple[float, float]]
) -> tuple[dict[str, float], dict[str, float]]:
    """Income and own-price elasticities of the top nests of the household's demand, from
    the CDE parameters of GTAP weighted by what it buys.

    As upstream does it: a product that the table does not have (chemicals and
    electricity, which GTAP 11 splits) counts with parameters 0, and the shares are of
    every nest together, not only of the top ones."""
    nests = settings.params["mapknestshr"]
    all_nests = list(dict.fromkeys(k for _, k in nests))
    lower = {k.lower(): k for k in all_nests}
    goods = {
        (a[2:].lower(), b): v for (a, b), v in nests.items() if a.lower() not in lower
    }
    inner = {(lower[a.lower()], b): v for (a, b), v in nests.items() if a.lower() in lower}  # fmt: skip
    parents = {b for _, b in inner}
    bought = {
        row[1].lower(): v
        for (row, col), v in flows.items()
        if row[0] == "COM" and col == HOUSEHOLD
    }

    def weighted(what: Mapping[str, float]) -> dict[str, float]:
        out = dict.fromkeys(all_nests, 0.0)
        for (good, nest), part in goods.items():
            out[nest] += part * bought.get(good, 0.0) * what.get(good, 0.0)
        return out

    def rolled(what: Mapping[str, float]) -> dict[str, float]:
        out = dict(what)
        for nest in parents:
            out[nest] = sum(v * what[a] for (a, b), v in inner.items() if b == nest)
        return out

    share = weighted(dict.fromkeys(bought, 1.0))
    for _ in range(3):  # upstream's three levels of nests
        share = rolled(share)

    def average(position: int) -> dict[str, float]:
        out = weighted({good: v[position] for good, v in cde.items()})
        out = {k: v / share[k] if share[k] else 0.0 for k, v in out.items()}
        for _ in range(3):
            total = rolled({k: v * share[k] for k, v in out.items()})
            out = {
                k: (total[k] / share[k] if share[k] else out[k])
                if k in parents
                else out[k]
                for k in out
            }
        return out

    subp, incp = average(0), average(1)
    whole = sum(share.values())
    top = [k for k in all_nests if share[k] and k not in {a for a, _ in inner}]
    s = {k: share[k] / whole for k in top}
    mean_e = sum(s[k] * incp[k] for k in top)
    mean_eb = sum(s[k] * incp[k] * subp[k] for k in top)
    mean_b = sum(s[k] * subp[k] for k in top)
    income = {
        k: (incp[k] * subp[k] - mean_eb) / mean_e - (subp[k] - 1) + mean_b for k in top
    }
    price = {
        k: (1 - subp[k]) * (s[k] - 1) - s[k] * (subp[k] + income[k] - mean_b)
        for k in top
    }
    return income, price


def _activity_parameters(
    flows: Flows, settings: Settings, region: str, production: Cells
) -> Cells:
    out = {k: v for k, v in settings.params["actpar"].items() if k[1] != "physProd"}
    known = {a.lower(): a for a in settings.members("is")}
    for (where, activity), tons in production.items():
        if where.lower() == region.lower() and activity.lower() in known:
            out[known[activity.lower()], "physProd", ""] = tons * 1e-3
    capital = {
        _label(col).lower(): v
        for (row, col), v in flows.items()
        if row[0] == "FAC" and row[1].lower() == "capital" and col[0] == "ACT"
    }
    rates = {k: v for k, v in out.items() if k[1:] == ("depr", "")}
    mean = sum(v * capital.get(k[0].lower(), 0.0) for k, v in rates.items())
    scale = DEPRECIATION * sum(capital.get(k[0].lower(), 0.0) for k in rates) / mean
    return out | {k: v * scale for k, v in rates.items()}


def bridge(
    data: GTAPDatabase,
    region: str,
    adapted: Flows,
    flows: Flows,
    debt: ForeignDebt,
    folder: Path,
    settings: Path,
    options: SAMOptions | None = None,
) -> Bridge:
    """The bridge file of ``region``, from its SAM before (``adapted``, which the domestic
    debt is a share of) and after it is balanced (``flows``). ``folder`` has the data of the
    World Bank (production, projections, population) and ``settings`` the template of the
    bridge file and the demand parameters."""
    options = options or SAMOptions()
    fixed = read_settings(settings / "settings.gdx")
    region = data.region(region)
    gdp = _gdp(flows)
    bought = sum(
        v for (row, col), v in adapted.items() if row[0] == "COM" and col == GOVERNMENT
    )
    default = {k[0].lower(): v for k, v in fixed.params["defpar"].items()}
    default |= {
        "gdp": gdp,
        "depr0": DEPRECIATION,
        "capoutrate0": sum(data.flow("vdep", region).values()) / DEPRECIATION / gdp,
        "debtstkd0": bought * options.government_debt,
        "debtintd0": options.debt_interest if options.government_debt else 1e-6,
        "debtstkf0": debt.stock if options.government_debt * options.new_debt else 0.0,
        "debtintf0": 100 * debt.interest / debt.stock if debt.stock else 1e-6,
    }
    income, own_price = household_elasticities(
        flows, fixed, cde_parameters(settings / "cde.csv", region)
    )
    # services are not in GTAP's table: as upstream does it, the template gives their price
    # elasticity and ``defPar`` the one of income
    price = {
        nest: v
        for (_, what, nest), v in fixed.params["hohpar"].items()
        if what == "prcElas0"
    } | own_price
    projected = {
        year: v
        for (year, where), v in _read(folder / "MFMODgdp.gdx", "MFMODgdp").items()
        if where.lower() == region.lower() and int(year) >= BASE_YEAR
    }
    years = [str(y) for y in range(BASE_YEAR, LAST_PROJECTED + 1)]
    growth = projected if any(projected.values()) else dict.fromkeys(years, DEFAULT_GROWTH)  # fmt: skip
    population: Cells = {
        (age, year): v
        for (where, age, year), v in _read(folder / "unPop.gdx", "unPop").items()
        if where.lower() == region.lower()
    }
    if not population:
        raise ValueError(f"no population projection for {region}")
    return Bridge(
        region,
        fixed,
        model_sam(flows, fixed),
        default,
        _activity_parameters(
            flows, fixed, region, _read(folder / "faoProd.gdx", "p_GTAPProd")
        ),
        income,
        price,
        growth,
        population,
    )
