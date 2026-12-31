"""Pyomo models with periods: the reflection, and the PeriodModel over it.

Blocks write their equations for one period, with no time index. ``reflect``
copies that single-period (SP) Pyomo model into a new one where every variable
and every equation gets a trailing period index ``t``: one copy of each row per
period, each reading its own period's variables. The equations are never
rewritten between periods; what changes between periods is the value of a
fixed variable (an instrument, ADR-0003).

A general version of ``GTAPMultiPeriodModel.build_vars`` and
``build_equations_all_periods`` (``templates/gtap/gtap_model_multiperiod.py``),
without the GTAP-only pieces.

``PyomoPeriodModel`` gives the run machinery (steps, driver) the operations of
``equilibria.core.period_model.PeriodModel`` over a reflected model, so they
never touch Pyomo themselves.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from typing import Any, cast

import pyomo.environ as pyo
from pyomo.core.expr.visitor import ExpressionReplacementVisitor


def _astuple(key: Any) -> tuple:
    return key if isinstance(key, tuple) else (key,)


def period_of(index: Any) -> Any:
    """The period of a reflected index: its last element."""
    return index[-1] if isinstance(index, tuple) else index


def exogenous(m: Any) -> frozenset[tuple[str, tuple]]:
    """``(variable name, index without t)`` of every cell fixed in the SP model."""
    return getattr(m, "_exogenous", frozenset())


def _check_periods(periods: Sequence[str]) -> list[str]:
    out = list(periods)
    if not out:
        raise ValueError("reflect needs at least one period")
    if len(set(out)) != len(out):
        raise ValueError(f"period names must be unique, got {out}")
    return out


def _reflect_vars(sp: Any, m: Any, periods: list[str]) -> set[tuple[str, tuple]]:
    fixed: set[tuple[str, tuple]] = set()
    for v in sp.component_objects(pyo.Var, active=True):
        cells = {_astuple(k): v[k] for k in v} if v.is_indexed() else {(): v[None]}
        index = [(*k, t) for k in cells for t in periods]
        first = next(iter(cells.values()))
        new: Any = pyo.Var(index, within=first.domain, dense=True)
        m.add_component(v.name, new)
        for k, cell in cells.items():
            if cell.fixed:
                fixed.add((v.name, k))
            for t in periods:
                target = new[(*k, t)]
                target.domain = cell.domain
                target.setlb(cell.lb)
                target.setub(cell.ub)
                target.set_value(cell.value, skip_validation=True)
                if cell.fixed:
                    target.fix()
    return fixed


def _substitutes(sp: Any, m: Any, period: str) -> dict[int, Any]:
    sub: dict[int, Any] = {}
    for v in sp.component_objects(pyo.Var, active=True):
        target = m.component(v.name)
        cells = {_astuple(k): v[k] for k in v} if v.is_indexed() else {(): v[None]}
        for k, cell in cells.items():
            sub[id(cell)] = target[(*k, period)]
    # a mutable parameter would stay a live reference to the throwaway SP model;
    # fold it to its value so the reflected rows are self-contained
    for prm in sp.component_objects(pyo.Param, active=True):
        if prm.mutable:
            for k in prm:
                with contextlib.suppress(ValueError, TypeError):
                    sub[id(prm[k])] = float(pyo.value(prm[k]))
    return sub


def _emit(body: Any, lb: float | None, ub: float | None, equality: bool) -> Any:
    if equality:
        return body == lb
    if lb is not None and ub is not None:
        return (lb, body, ub)
    if lb is not None:
        return body >= lb
    if ub is not None:
        return body <= ub
    return pyo.Constraint.Skip


def _reflect_constraints(sp: Any, m: Any, periods: list[str]) -> None:
    visitors = {
        t: ExpressionReplacementVisitor(substitute=_substitutes(sp, m, t))
        for t in periods
    }
    for con in sp.component_objects(pyo.Constraint, active=True):
        rows: dict[tuple, tuple] = {}
        cells = (
            {_astuple(k): con[k] for k in con} if con.is_indexed() else {(): con[None]}
        )
        for t in periods:
            for k, cell in cells.items():
                if not cell.active:
                    continue
                # the bounds as numbers: a mutable parameter in a bound would
                # otherwise stay a live reference to the throwaway SP model
                rows[(*k, t)] = (
                    visitors[t].walk_expression(cell.body),
                    cell.lb,
                    cell.ub,
                    cell.equality,
                )

        def rule(_m: Any, *key: Any, rows: dict = rows) -> Any:
            return _emit(*rows[key])

        m.add_component(con.name, pyo.Constraint(list(rows), rule=rule))


def reflect(sp: Any, periods: Sequence[str]) -> Any:
    """A new model with every variable and equation of ``sp`` copied per period.

    Each variable cell keeps its value, bounds, domain and fixed state in every
    period; cells fixed in ``sp`` are listed by :func:`exogenous`. Each equation
    is copied once per period, reading that period's variables. Objectives are
    not copied.
    """
    names = _check_periods(periods)
    m = pyo.ConcreteModel(name=sp.name)
    m.t = pyo.Set(initialize=names, ordered=True)
    m._exogenous = frozenset(_reflect_vars(sp, m, names))
    _reflect_constraints(sp, m, names)
    return m


def period_residual(m: Any, period: str) -> float:
    """Largest ``|body - bound|`` over the active equation cells of ``period``."""
    return worst_row(m, period)[1]


def worst_row(
    m: Any, period: str, only: Collection[str] | None = None
) -> tuple[str, float]:
    """The active equation cell of ``period`` furthest from its bound (``""`` when
    every one holds exactly) and its ``|body - bound|``; ``only`` some equations."""
    name, worst = "", 0.0
    for con in m.component_objects(pyo.Constraint, active=True):
        if only is not None and con.name not in only:
            continue
        for k in con:
            cell = con[k]
            if not cell.active or period_of(k) != period:
                continue
            body = pyo.value(cell.body)
            lb, ub = cell.lb, cell.ub
            gap = 0.0
            if lb is not None and body < lb:
                gap = lb - body
            if ub is not None and body > ub:
                gap = max(gap, body - ub)
            if lb is not None and ub is not None and lb == ub:
                gap = abs(body - lb)
            if gap > worst:
                name, worst = cell.name, gap
    return name, worst


class PyomoPeriodModel:
    """``PeriodModel`` over a reflected Pyomo model (``self.pyomo``)."""

    backend = "pyomo"

    def __init__(self, pyomo: Any) -> None:
        self.pyomo = pyomo

    @property
    def periods(self) -> tuple[str, ...]:
        return tuple(self.pyomo.t)

    def exogenous(self) -> frozenset[tuple[str, tuple]]:
        return exogenous(self.pyomo)

    def _cell(self, name: str, index: tuple, period: str) -> Any:
        return self.pyomo.component(name)[(*index, period)]

    def cells(self, period: str) -> Iterator[tuple[str, tuple]]:
        for v in self.pyomo.component_objects(pyo.Var, active=True):
            for k in v:
                key = _astuple(k)
                if key[-1] == period:
                    yield v.name, key[:-1]

    def value(self, name: str, index: tuple, period: str) -> float:
        return pyo.value(self._cell(name, index, period))

    def set_value(self, name: str, index: tuple, period: str, value: float) -> None:
        self._cell(name, index, period).set_value(value, skip_validation=True)

    def fix(
        self, name: str, index: tuple, period: str, value: float | None = None
    ) -> None:
        cell = self._cell(name, index, period)
        if value is None:
            cell.fix()
        else:
            cell.fix(value)

    def unfix(self, name: str, index: tuple, period: str) -> None:
        self._cell(name, index, period).unfix()

    def is_fixed(self, name: str, index: tuple, period: str) -> bool:
        return bool(self._cell(name, index, period).fixed)

    def activate_rows(self, period: str) -> None:
        for con in self.pyomo.component_objects(pyo.Constraint):
            for k in con:
                row = con[k]
                if period_of(k) == period:
                    row.activate()
                else:
                    row.deactivate()

    def residual(self, period: str) -> float:
        return period_residual(self.pyomo, period)

    def worst_row(
        self, period: str, only: Collection[str] | None = None
    ) -> tuple[str, float]:
        return worst_row(self.pyomo, period, only)

    def clone(self) -> PyomoPeriodModel:
        return PyomoPeriodModel(self.pyomo.clone())

    # ── per-variable and per-row operations ────────────────────────────────

    def _by_period(self, comp: Any, period: str) -> dict[tuple, Any]:
        """``{index without period: component data}`` for ``period``. The index
        of a component never changes after the build, so it is computed once."""
        cache = self.__dict__.setdefault("_period_index", {})
        key = (id(comp), period)
        if key not in cache:
            out: dict[tuple, Any] = {}
            for k in comp:
                kt = _astuple(k)
                if kt and kt[-1] == period:
                    out[kt[:-1]] = comp[k]
            cache[key] = out
        return cache[key]

    def _var(self, name: str, period: str) -> dict[tuple, Any]:
        comp = self.pyomo.component(name)
        if comp is None or comp.ctype is not pyo.Var:
            raise KeyError(f"no variable {name!r}")
        return self._by_period(comp, period)

    def _row(self, name: str, period: str) -> dict[tuple, Any]:
        comp = self.pyomo.component(name)
        if comp is None or comp.ctype is not pyo.Constraint:
            raise KeyError(f"no row {name!r}")
        return self._by_period(comp, period)

    def var_names(self) -> tuple[str, ...]:
        return tuple(v.name for v in self.pyomo.component_objects(pyo.Var))

    def row_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.pyomo.component_objects(pyo.Constraint))

    def has_var(self, name: str) -> bool:
        comp = self.pyomo.component(name)
        return comp is not None and comp.ctype is pyo.Var

    def has_row(self, name: str) -> bool:
        comp = self.pyomo.component(name)
        return comp is not None and comp.ctype is pyo.Constraint

    def var_cells(self, name: str, period: str) -> tuple[tuple, ...]:
        return tuple(self._var(name, period))

    def row_cells(self, name: str, period: str) -> tuple[tuple, ...]:
        return tuple(self._row(name, period))

    def values(self, name: str, period: str) -> dict[tuple, float]:
        return {
            k: math.nan if c.value is None else float(c.value)
            for k, c in self._var(name, period).items()
        }

    def set_values(self, name: str, period: str, levels: Mapping[tuple, float]) -> None:
        cells = self._var(name, period)
        for k, v in levels.items():
            cells[k].set_value(v, skip_validation=True)

    def fix_cells(
        self, name: str, period: str, levels: Mapping[tuple, float | None]
    ) -> None:
        cells = self._var(name, period)
        for k, v in levels.items():
            if v is None:
                cells[k].fix()
            else:
                cells[k].fix(v)

    def unfix_cells(self, name: str, period: str, cells: Iterable[tuple]) -> None:
        data = self._var(name, period)
        for k in cells:
            data[k].unfix()

    def fix_all(
        self, name: str, period: str, *, keep: frozenset[tuple] = frozenset()
    ) -> None:
        for k, c in self._var(name, period).items():
            if k not in keep:
                c.fix()

    def unfix_all(
        self, name: str, period: str, *, keep: frozenset[tuple] = frozenset()
    ) -> None:
        for k, c in self._var(name, period).items():
            if k not in keep:
                c.unfix()

    def fixed_cells(self, name: str, period: str) -> frozenset[tuple]:
        return frozenset(k for k, c in self._var(name, period).items() if c.fixed)

    def bounds(
        self, name: str, period: str
    ) -> dict[tuple, tuple[float | None, float | None]]:
        return {k: (c.lb, c.ub) for k, c in self._var(name, period).items()}

    def set_bounds(
        self,
        name: str,
        period: str,
        bounds: Mapping[tuple, tuple[float | None, float | None]],
    ) -> None:
        cells = self._var(name, period)
        for k, (lb, ub) in bounds.items():
            if lb is not None:
                cells[k].setlb(lb)
            if ub is not None:
                cells[k].setub(ub)

    def free_cells(self, name: str, period: str, cells: Iterable[tuple]) -> None:
        data = self._var(name, period)
        for k in cells:
            c = data[k]
            c.domain = pyo.Reals
            c.setlb(None)
            c.setub(None)

    def active_rows(self, name: str, period: str) -> frozenset[tuple]:
        return frozenset(k for k, c in self._row(name, period).items() if c.active)

    def set_rows_active(
        self, name: str, period: str, cells: Iterable[tuple], active: bool
    ) -> None:
        data = self._row(name, period)
        for k in cells:
            if active:
                data[k].activate()
            else:
                data[k].deactivate()

    def set_all_rows_active(self, name: str, period: str, active: bool) -> None:
        self.set_rows_active(name, period, list(self._row(name, period)), active)
