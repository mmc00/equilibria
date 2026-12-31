"""The household's demand system, CDE (``inc/cal/calCDE.inc``)."""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

_START = 0.98  # the largest first guess of a substitution parameter


def fit_cde(
    shares: Mapping[str, float],
    income: Mapping[str, float],
    price: Mapping[str, float],
) -> tuple[dict[str, float], dict[str, float]]:
    """The expansion and substitution parameters (``eh``, ``bh``) of each good whose
    income and own-price elasticities are the nearest to ``income`` and ``price``,
    weighted by the budget ``shares``. A luxury stays a luxury and a necessity a necessity.

    Demand reads the proportions of the expansion parameters only (utility is an index), so
    their level is the one the solver ends at, and says nothing."""
    import pyomo.environ as pyo

    from equilibria.solver.ipopt import ipopt

    goods = [g for g, v in shares.items() if v]
    model: Any = pyo.ConcreteModel()
    model.e = pyo.Var(goods, bounds=(1e-6, 2.0))
    model.b = pyo.Var(goods, bounds=(1e-4, 0.9999))
    expand: dict[str, Any] = {g: model.e[g] for g in goods}
    substitute: dict[str, Any] = {g: model.b[g] for g in goods}
    for g in goods:
        expand[g].set_value(min(max(income[g], 1e-6), 2.0))
        substitute[g].set_value(min(max((income[g] - price[g]) / 2, 1e-4), _START))
    mean_e = sum(shares[g] * expand[g] for g in goods)
    mean_b = sum(shares[g] * substitute[g] for g in goods)
    mean_eb = sum(shares[g] * expand[g] * substitute[g] for g in goods)
    found_income = {
        g: (expand[g] * substitute[g] - mean_eb) / mean_e - (substitute[g] - 1) + mean_b
        for g in goods
    }
    found_price = {
        g: (1 - substitute[g]) * (shares[g] - 1)
        - shares[g] * (substitute[g] + found_income[g] - mean_b)
        for g in goods
    }
    model.gap = pyo.Objective(
        expr=sum(
            shares[g]
            * ((found_price[g] - price[g]) ** 2 + (found_income[g] - income[g]) ** 2)
            for g in goods
        )
    )
    limits: Any = pyo.ConstraintList()
    model.limits = limits
    for g in goods:
        if income[g] != 1:
            limits.add((found_income[g] - 1) * (income[g] - 1) >= 0)
    status = ipopt()(SimpleNamespace(pyomo=model))
    if status != "optimal":
        raise ValueError(
            f"the household's demand cannot be calibrated: IPOPT says {status}"
        )
    return (
        {g: float(pyo.value(expand[g])) for g in goods},
        {g: float(pyo.value(substitute[g])) for g in goods},
    )
