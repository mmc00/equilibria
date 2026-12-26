"""GTAP's model with periods, as its steps see it (ADR-0011).

``GTAPPeriodModel`` is the core ``PeriodModel`` plus what GTAP's period recipe
needs that is not a cell edit: the reference fixing of a single-period model,
rebuilding a row (altertax ``and``/``ava``), solving a row for its own variable
(the welfare tail), writing a shock. Each backend implements it; the steps in
``templates/gtap/steps.py`` use only these operations.

The Pyomo implementation is ``templates/gtap/pyomo_periods.GTAPPyomoPeriodModel``.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from equilibria.core.period_model import Index, PeriodModel
from equilibria.core.run_check import RunCheck

#: Relative distance to a positive lower bound under which a variable is on it.
FLOOR_RTOL = 1e-6


@dataclass(frozen=True)
class Reference:
    """What a single-period model with the period's closure fixes and bounds,
    by variable, with indices without the period."""

    fixed: dict[str, dict[Index, float]] = field(default_factory=dict)
    bounds: dict[str, dict[Index, tuple[float | None, float | None]]] = field(
        default_factory=dict
    )


@dataclass(frozen=True)
class Staged:
    """The closure and parameters the next solve of ``period`` uses
    (``GTAPPeriodModel.stage``)."""

    closure: Any
    params: Any
    gtap_mode: bool
    period: str


class GTAPPeriodModel(PeriodModel, Protocol):
    run_checks: dict[str, RunCheck]
    """What ``check_run`` measured in each solved period."""

    def walras_gap(self, period: str) -> float | None:
        """Income minus spending of the residual region at the current point;
        ``None`` when the backend cannot measure it."""
        ...

    def worst_row(self, period: str) -> tuple[str, float]:
        """The row furthest from its bound and by how much; the name is ``""`` when
        the backend only knows the size."""
        ...

    def on_floor(self, period: str) -> tuple[str, ...]:
        """The free variables of ``period`` at a positive lower bound."""
        ...

    def exogenous(self) -> frozenset[tuple[str, Index]]:
        """The instrument cells exogenous in the shock period (an ``@overwrite``
        hook may free some there; in base and check every instrument is
        exogenous: see ``exogenous_cells``)."""
        ...

    def exogenous_cells(self, name: str, period: str) -> frozenset[Index]:
        """The cells of ``name`` that are exogenous instruments in ``period``:
        never freed, re-seeded or re-bounded by a step."""
        ...

    def freeze_inactive(self, period: str) -> None:
        """Only ``period`` is free: its cells unfixed and its rows on; every other
        period's cells fixed at their level and its rows off. The exogenous cells
        (``exogenous_cells``) are left as they are (``freeze_by_cells``)."""
        ...

    def free_unbounded(self, period: str, bounded: Collection[str]) -> None:
        """No bounds on the cells of ``period`` of every variable not in ``bounded``,
        but the exogenous ones (``free_by_cells``)."""
        ...

    def seed_levels(self, period: str, prior: str) -> None:
        """The cells of ``period`` neither exogenous nor fixed take their level in
        ``prior`` (``seed_by_cells``)."""
        ...

    @property
    def residual_region(self) -> str: ...

    @property
    def base_calibrated(self) -> bool:
        """The model was built with the settled seed (F3.5)."""
        ...

    @property
    def settled_seed(self) -> Mapping[str, Mapping[Any, Any]] | None:
        """``{variable: {index without period: level}}`` from the settle, or None."""
        ...

    @property
    def staged(self) -> Staged | None: ...

    def stage(self, closure: Any, params: Any, *, gtap_mode: bool, period: str) -> None:
        """Record the closure and parameters the next solve (of ``period``) uses."""
        ...

    def record_solve(self, result: Mapping[str, Any]) -> None:
        """The solver's result for the staged period; ``residual`` reports its
        ``"residual"``."""
        ...

    def residual(self, period: str) -> float:
        """The residual the last solve measured, when it solved ``period``;
        NaN when the period was not solved (GTAP does not re-evaluate its rows:
        on 20x41 that costs ~10 s a period, and the old driver reported the
        solver's residual)."""
        ...

    def sp_reference(
        self, closure: Any, params: Any, period: str, *, fresh: bool
    ) -> Reference:
        """The single-period reference with ``closure``. ``fresh=False`` reuses
        the last one while the closure does not change (and shares it across
        runs on the same ``params``); ``fresh=True`` builds it anew."""
        ...

    def replicate_reference(
        self, closure: Any, params: Any, period: str, *, fresh: bool
    ) -> None:
        """Fix what ``sp_reference`` fixes in ``period`` (cells already fixed keep
        their level) and copy its bounds: ``apply_reference``, which a backend may
        do in bulk."""
        ...

    def recalibrate_and_ava(self, period: str, prior: str, params: Any) -> int:
        """altertax: rebuild ``eq_nd``/``eq_va`` of ``period`` with and/ava from
        ``prior``'s levels. Returns the rows rebuilt."""
        ...

    def refresh_fisher_aggregates(self) -> None:
        """Recompute the named Fisher aggregates from the sums they define."""
        ...

    def solve_welfare_tail(self, period: str) -> int:
        """Solve each muted welfare row of ``period`` for its own variable."""
        ...

    def recompute_ifsub_report_vars(self, period: str, params: Any) -> int:
        """ifSUB: recompute the report variables from the solved levels."""
        ...

    def write_shock(self, shock: Mapping[str, Mapping[Index, float]]) -> None:
        """Write ``{instrument: {cell: %}}`` into the shock period."""
        ...

    def write_default_tariff(self, *, gtap_mode: bool) -> None: ...

    def shock_labels(self) -> list[str]:
        """``name(cell)`` of each shock cell that differs from the check."""
        ...

    def check_endowment_shock_entered(self) -> None:
        """Raise if an endowment shock did not reach the solution."""
        ...

    def debug_before_solve(self, period: str) -> None: ...


def at_floor(level: float | None, lower: float | None) -> bool:
    """At a positive lower bound (within ``FLOOR_RTOL``). A zero bound is left alone:
    a quantity at zero is usually a real corner."""
    return (
        level is not None
        and lower is not None
        and lower > 0.0
        and level <= lower * (1.0 + FLOOR_RTOL)
    )


def apply_reference(m: GTAPPeriodModel, ref: Reference, period: str) -> None:
    """``replicate_reference`` cell by cell: fix ``ref.fixed`` where this period
    has the cell and it is not fixed yet, then set ``ref.bounds`` where it has it."""
    for name, cells in ref.fixed.items():
        if not m.has_var(name):
            continue
        here = set(m.var_cells(name, period))
        fixed = m.fixed_cells(name, period)
        m.fix_cells(
            name,
            period,
            {k: v for k, v in cells.items() if k in here and k not in fixed},
        )
    for name, cells in ref.bounds.items():
        if not m.has_var(name):
            continue
        here = set(m.var_cells(name, period))
        m.set_bounds(name, period, {k: b for k, b in cells.items() if k in here})


def free_by_cells(m: GTAPPeriodModel, period: str, bounded: Collection[str]) -> None:
    """``free_unbounded`` through the cell operations."""
    for name in m.var_names():
        if name in bounded:
            continue
        exo = m.exogenous_cells(name, period)
        m.free_cells(
            name, period, [k for k in m.var_cells(name, period) if k not in exo]
        )


def seed_by_cells(m: GTAPPeriodModel, period: str, prior: str) -> None:
    """``seed_levels`` through the cell operations."""
    for name in m.var_names():
        exo = m.exogenous_cells(name, period)
        fixed = m.fixed_cells(name, period)
        source = m.values(name, prior)
        m.set_values(
            name,
            period,
            {
                k: source[k]
                for k in m.var_cells(name, period)
                if k not in exo and k not in fixed and k in source
            },
        )


def freeze_by_cells(m: GTAPPeriodModel, period: str) -> None:
    """``GTAPPeriodModel.freeze_inactive`` through the cell operations of any
    ``PeriodModel``."""
    for name in m.var_names():
        for t in m.periods:
            exo = m.exogenous_cells(name, t)
            if t == period:
                m.unfix_all(name, t, keep=exo)
            else:
                m.fix_all(name, t, keep=exo)
    for name in m.row_names():
        for t in m.periods:
            m.set_all_rows_active(name, t, t == period)
