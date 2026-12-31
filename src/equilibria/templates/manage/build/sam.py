"""MANAGE's SAM of a region, from its GTAP SAM (``gtapSamV6.gms``).

``sam_from_gtap`` gives the flows of the database. This module makes what only MANAGE
needs, in the order of the program of the World Bank: it drops the smallest cells, adds the
enterprises, the abatement activity (``macc``), the debt and the transfers
(:func:`adapt`), and closes the small gaps that this leaves (:func:`balance`).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from equilibria.babel.gdx.reader import read_gdx, read_parameter_values
from equilibria.sam_tools.gtap import (
    EXPORTS,
    GOVERNMENT,
    HOUSEHOLD,
    IMPORTS,
    INCOME,
    INVESTMENT,
    LAND,
    OUTPUT,
    SALES,
    WORLD,
    GTAPDatabase,
    sam_from_gtap,
)

Account = tuple[str, str]
Flows = dict[tuple[Account, Account], float]

ENTERPRISE = ("ENT", "enterprise")
DEBT = ("DEBT", "debt")
MACC, MACC_GOOD = ("ACT", "macc"), ("COM", "macc")

#: What the abatement activity buys (``p_maccShare``), before it is scaled to one.
MACC_INPUTS = {
    "obs": 0.15, "ofi": 0.03, "cmn": 0.03, "ros": 0.15, "ely": 0.10, "isr": 0.01,
    "ele": 0.05, "cns": 0.12, "lum": 0.01, "ome": 0.21, "trd": 0.03,
}  # fmt: skip


@dataclass(frozen=True)
class SAMOptions:
    """The settings of the program, with the defaults of its interface."""

    min_output: float = 3.0  # millions of dollars: a smaller activity is dropped
    min_cost_share: float = 1e-4  # a smaller input of a buyer is dropped
    government_debt: float = 0.5  # domestic debt over government purchases
    debt_interest: float = 5.0  # percent
    debt_principal: float = 2.0  # percent of the debt paid back in the year
    new_debt: float = 0.05  # over government purchases
    foreign_share: float = 0.1  # percent of labour and capital income paid abroad


@dataclass(frozen=True)
class ForeignDebt:
    """The foreign debt of the government, in millions of dollars (``debtData``)."""

    stock: float = 0.0
    interest: float = 0.0
    principal: float = 0.0
    new: float = 0.0


def foreign_debt(path: Path, region: str, year: str = "2017") -> ForeignDebt:
    """The debt of ``region`` in the World Bank's file (``debtData.gdx``). A region that
    is not there has none."""
    found = {
        key[1].lower(): value * 1e-6
        for key, value in read_parameter_values(read_gdx(path), "debtData").items()
        if key[0].lower() == region.lower() and key[2] == year
    }
    names = ("debtstk", "debtint", "debtprinciple", "newdebt")
    values = [found.get(name, 0.0) for name in names]
    if any(math.isnan(value) for value in values):
        raise ValueError(f"{path}: the debt of {region} in {year} is not defined")
    return ForeignDebt(*values)


def _is(name: str, account: Account) -> bool:
    return account[1].lower() == name


def _clean(
    flows: Mapping, data: GTAPDatabase, region: str, options: SAMOptions
) -> Flows:
    """The GTAP flows without the smallest cells and with some capital in every
    activity."""
    sold: dict[Account, float] = defaultdict(float)
    bought: dict[Account, float] = defaultdict(float)
    for (row, col), value in flows.items():
        if row[0] == "ACT" and value > 1e-9:
            sold[row] += value
        if row[0] == "COM":
            bought[col] += value
    active = {a for a, value in sold.items() if value > options.min_output}
    out: Flows = {}
    sales: dict[Account, float] = defaultdict(float)
    for (row, col), value in flows.items():
        if row[0] == "ACT":
            if row in active and value > 1e-9:
                out[row, col] = value
        elif row[0] == "COM" and col != WORLD:
            small = value < options.min_cost_share * bought[col]
            if col[0] == "ACT":
                small = small or value <= 1e-9 or col not in active
            if small:
                sales[row] -= value
            else:
                out[row, col] = value
        elif row[0] == "FAC" and col in active and value > 1e-9:
            out[row, col] = value
    made = {col for (row, col) in out if row[0] == "ACT"}
    _some_capital(out, active, sold)

    for (row, col), value in flows.items():
        if row == SALES:
            sales[col] += value
        elif row in (OUTPUT,) or (row[0] == "TAX" and col[0] == "ACT"):
            if col in active:
                out[row, col] = value
        elif (
            row in (WORLD, IMPORTS)
            or (row == EXPORTS and col in made)
            or (col == WORLD and row[0] == "COM" and row in made)
        ):
            out[row, col] = value
    for com, value in sales.items():
        out[SALES, com] = value

    # incomes: every activity's output tax reaches the government, also of the dropped
    for (row, col), value in list(out.items()):
        if row[0] == "FAC":
            _add(out, HOUSEHOLD, row, value)
            _add(out, INCOME, HOUSEHOLD, value)
        if row[0] == "TAX" and row != OUTPUT:
            _add(out, GOVERNMENT, row, value)
    out[GOVERNMENT, OUTPUT] = flows.get((GOVERNMENT, OUTPUT), 0.0)
    received = data.flow("evoa" if data.classic else "evos", region)
    kept = sum(v for key, v in received.items() if key[0] not in data.zones)
    if data.zones:  # the program does not tax the income of land split among zones
        kept -= sum(v for key, v in received.items() if key[0] in LAND)
        rent = data.flow("vfm" if data.classic else "evfb", region)
        kept += sum(v for (f, _), v in rent.items() if f in data.zones)
    _add(out, INCOME, HOUSEHOLD, -kept)
    out[GOVERNMENT, INCOME] = out[INCOME, HOUSEHOLD]
    return out


def _add(flows: Flows, row: Account, col: Account, value: float) -> None:
    flows[row, col] = flows.get((row, col), 0.0) + value


def _some_capital(flows: Flows, active: set[Account], sold: Mapping) -> None:
    """At least 1 % of the factor cost of an activity, and 0.05 % of its output, is
    capital: the vintages need it."""
    factors: dict[Account, dict[Account, float]] = defaultdict(dict)
    for (row, col), value in flows.items():
        if row[0] == "FAC":
            factors[col][row] = value
    for activity in active:
        costs = factors.get(activity)
        if not costs:
            continue

        def short(costs: Mapping, floor: float = 5e-4 * sold[activity]) -> bool:
            capital = sum(v for f, v in costs.items() if _is("capital", f))
            return capital <= max(1e-7, floor, 1e-2 * sum(costs.values()))

        if short(costs):
            costs = {f: v if _is("capital", f) else v * 0.99 for f, v in costs.items()}
        if short(costs):
            name = next((f for (r, _) in flows if _is("capital", f := r)), None)
            if name is None:
                raise ValueError("the database has no factor named capital")
            costs[name] = 1.01 * max(
                1e-7, 5e-4 * sold[activity], 1e-2 * sum(costs.values())
            )
        for factor, value in costs.items():
            flows[factor, activity] = value


def adapt(
    data: GTAPDatabase,
    region: str,
    debt: ForeignDebt,
    options: SAMOptions | None = None,
) -> Flows:
    """MANAGE's SAM before it is balanced: ``(receiver, payer) -> value``."""
    options = options or SAMOptions()
    region = data.region(region)
    sam = sam_from_gtap(data, region, land_zones=bool(data.zones), warn=False)
    keys = [(kind, name) for kind, name in sam.row_keys]
    values = sam.matrix
    raw = {
        (row, col): float(values[i, j])
        for i, row in enumerate(keys)
        for j, col in enumerate(keys)
        if values[i, j]
    }
    out = _clean(raw, data, region, options)
    capital = next(row for (_, row) in out if row[0] == "FAC" and _is("capital", row))
    half = out[HOUSEHOLD, capital] * 0.5
    out[ENTERPRISE, capital] = out[HOUSEHOLD, capital] = half
    out[HOUSEHOLD, ENTERPRISE] = half - sum(data.flow("vdep", region).values())
    _add_macc(out, data.zones, capital)
    _add_debt(out, debt, options)
    _close(out)
    _pay_factors_abroad(out, data.zones, options.foreign_share / 100)
    return {key: value for key, value in out.items() if value}


def _labour(flows: Mapping, zones: frozenset[str]) -> list[Account]:
    other = {"land", "capital", "natlres", "natres", "water"}
    return sorted(
        {
            row
            for (row, _) in flows
            if row[0] == "FAC" and row[1] not in zones and row[1].lower() not in other
        }
    )


def _add_macc(out: Flows, zones: frozenset[str], capital: Account) -> None:
    """The abatement activity: every activity buys a tiny part of it."""
    sold: dict[Account, float] = defaultdict(float)
    for (row, _), value in list(out.items()):
        if row[0] == "ACT":
            sold[row] += value
    total = sum(sold.values())
    size = min(1.0, 5e-8 * total)
    labour = _labour(out, zones)
    goods = {com[1].lower(): com for (row, com) in out if row[0] == "ACT"}
    for activity, value in sold.items():
        out[MACC_GOOD, activity] = value * size / total
    out[MACC, MACC_GOOD] = size
    out[capital, MACC] = 0.1 * size
    for factor in labour:
        out[factor, MACC] = 0.1 * size / len(labour)
    shares = sum(MACC_INPUTS.values())
    for name, share in MACC_INPUTS.items():
        out[goods.get(name, ("COM", name)), MACC] = 0.8 * size * share / shares


def _add_debt(out: Flows, debt: ForeignDebt, options: SAMOptions) -> None:
    """Domestic debt, invented from the purchases of the government, and foreign debt."""
    bought = sum(
        v for (row, col), v in out.items() if row[0] == "COM" and col == GOVERNMENT
    )
    stock = bought * options.government_debt
    paid = stock * (options.debt_principal + options.debt_interest) / 100
    borrowed = bought * options.new_debt
    out[DEBT, HOUSEHOLD] = borrowed
    out[HOUSEHOLD, DEBT] = paid
    _add(out, HOUSEHOLD, GOVERNMENT, borrowed - paid)

    principal = max(0.01 * debt.stock, debt.principal) or 0.05
    if options.government_debt * options.new_debt == 0:
        principal = 0.0
    abroad = principal + debt.interest + min(0.0, debt.new)
    out[GOVERNMENT, DEBT] = borrowed + max(0.0, debt.new)
    out[DEBT, GOVERNMENT] = paid + abroad
    out[WORLD, DEBT] = abroad
    out[DEBT, WORLD] = max(0.0, debt.new)
    net = debt.new - principal - debt.interest
    out[(WORLD, GOVERNMENT) if net > 0 else (GOVERNMENT, WORLD)] = abs(net)


def _close(out: Flows) -> None:
    """What each institution has left is its saving; a surplus of the government goes to
    the household, and foreign saving covers a household that spends too much."""

    def left(account: Account) -> float:
        return sum(v for (row, _), v in out.items() if row == account) - sum(
            v for (_, col), v in out.items() if col == account
        )

    saving = {a: left(a) for a in (ENTERPRISE, GOVERNMENT, HOUSEHOLD)}
    saving[WORLD] = sum(
        v if row == WORLD else -v
        for (row, col), v in out.items()
        if (row == WORLD and col[0] == "COM") or (col == WORLD and row[0] == "COM")
    )
    surplus = saving[GOVERNMENT]
    if surplus > 0:
        saving[HOUSEHOLD] += surplus
        saving[GOVERNMENT] = 0.0
        _add(out, HOUSEHOLD, GOVERNMENT, surplus)
    spent = -saving[HOUSEHOLD]
    if spent > 0 and saving[WORLD] > 0:
        moved = min(spent, saving[WORLD] * 0.9)
        # the program adds this to the three cells, also to the saving it takes from
        extra = 0.05 * sum(v for (_, col), v in out.items() if col == GOVERNMENT)
        if saving[GOVERNMENT]:
            extra += 0.05 * saving[GOVERNMENT]
        saving[HOUSEHOLD] += moved + extra
        saving[WORLD] += extra - moved
        _add(out, HOUSEHOLD, WORLD, moved + extra)
    for account, value in saving.items():
        out[INVESTMENT, account] = value


def _pay_factors_abroad(out: Flows, zones: frozenset[str], share: float) -> None:
    capital = [row for (row, _) in out if row[0] == "FAC" and _is("capital", row)][:1]
    for factor in _labour(out, zones) + capital:
        value = out.get((HOUSEHOLD, factor), 0.0) * share
        out[WORLD, factor] = value
        _add(out, HOUSEHOLD, factor, -value)
        _add(out, HOUSEHOLD, WORLD, value)


def balance(flows: Flows) -> Flows:
    """The closest SAM to ``flows`` where every account receives what it pays: the least
    squares of the relative changes, with the limits of the program (``hpd``). A cell keeps
    its sign, and no cell is added."""
    import pyomo.environ as pyo

    from equilibria.solver.ipopt import ipopt

    cells = list(flows)
    size = {key: flows[key] + 1e-6 for key in cells}
    model: Any = pyo.ConcreteModel()
    # the unknown is the relative change, so that every cell has the same scale
    model.x = pyo.Var(range(len(cells)), initialize=0.0)
    change: list[Any] = [model.x[i] for i in range(len(cells))]
    now = {key: flows[key] + size[key] * change[i] for i, key in enumerate(cells)}
    model.gap = pyo.Objective(expr=sum(change[i] ** 2 for i in range(len(cells))))
    rows: dict[Account, list] = defaultdict(list)
    cols: dict[Account, list] = defaultdict(list)
    for (row, col), value in now.items():
        rows[row].append(value)
        cols[col].append(value)
    limits: Any = pyo.ConstraintList()
    model.limits = limits
    for i, key in enumerate(cells):
        # the smallest size of a cell is 1e-6
        edge = (math.copysign(1e-6, flows[key]) - flows[key]) / size[key]
        if (flows[key] > 0) == (size[key] > 0):
            change[i].setlb(edge)
        else:
            change[i].setub(edge)
    total = {a: sum(abs(flows[k]) for k in cells if a in k) for a in rows | cols}
    for account in rows | cols:
        # over the size of the account
        limits.add((sum(rows[account]) - sum(cols[account])) / total[account] == 0)

    made: dict[Account, list] = defaultdict(list)
    for (row, col), value in now.items():
        if row[0] == "ACT":
            made[col].append(value)
    for (row, col), value in now.items():
        if col == WORLD and row[0] == "COM":
            tax = now.get((EXPORTS, row), 0.0)
            unit = 1 / abs(flows[row, col])
            limits.add(unit * (sum(made[row]) * 0.99 - 1e-6 + tax - value) >= 0)
            if (EXPORTS, row) in now:
                limits.add(unit * (value - tax * 0.1 - 1e-6) >= 0)
        if row[0] == "FAC" and col[0] == "ACT":
            tax = now.get((("TAX", f"factor {row[1]}"), col), 0.0)
            limits.add((tax + 1e-6 + 0.75 * value) / flows[row, col] >= 0)
        if row[0] == "FAC" and _is("capital", row) and col[0] == "ACT":
            # what the activity sells of the goods it also buys, as the program has it
            output = sum(
                sale
                for (act, com), sale in now.items()
                if act == col and (com, act) in now
            )
            limits.add((value - 5e-4 * output - 1e-6) / flows[row, col] >= 0)
    status = ipopt()(SimpleNamespace(pyomo=model))
    if status != "optimal":
        raise ValueError(f"the SAM cannot be balanced: IPOPT says {status}")
    return {key: float(pyo.value(value)) for key, value in now.items()}
