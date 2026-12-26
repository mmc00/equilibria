"""GTAPPeriodModel over the Pyomo multiperiod model ``build_block_model`` builds.

The cell operations are ``PyomoPeriodModel``'s. The GTAP operations call the
helpers of the multiperiod driver they replace, so both routes run the same code
until the old one is deleted.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from typing import Any

import pyomo.environ as pyo

from equilibria.backends.pyomo_periods import PyomoPeriodModel, worst_row
from equilibria.core.run_check import RunCheck
from equilibria.templates.gtap.instruments import exogenous_test
from equilibria.templates.gtap.period_model import (
    Reference,
    Staged,
    at_floor,
    free_by_cells,
    freeze_by_cells,
    seed_by_cells,
)
from equilibria.templates.gtap.pyomo_ops import (
    mp_index,
    recalibrate_and_ava,
    recompute_ifsub_report_vars,
    solve_welfare_tail,
)


def _as_reference(snap: Any, period: str) -> Reference:
    fixed = {
        name: {mp_index(ix, k, period)[:-1]: v for k, v in cells}
        for name, (ix, cells) in snap.fixed.items()
    }
    bounds = {
        name: {mp_index(ix, k, period)[:-1]: (lb, ub) for k, lb, ub in cells}
        for name, (ix, cells) in snap.bounds.items()
    }
    return Reference(fixed, bounds)


class GTAPPyomoPeriodModel(PyomoPeriodModel):
    """``GTAPPeriodModel`` over a GTAP multiperiod Pyomo model (``self.pyomo``)."""

    def __init__(self, pyomo: Any) -> None:
        super().__init__(pyomo)
        self._staged: Staged | None = None
        self._preparer: Any = None
        self.last_solve: dict[str, Any] | None = None
        self._solved_period: str | None = None
        self.run_checks: dict[str, RunCheck] = {}

    # ── exogeneity ─────────────────────────────────────────────────────────

    def exogenous_cells(self, name: str, period: str) -> frozenset[tuple]:
        if name not in getattr(self.pyomo, "_exogenous_instruments", ()):
            return frozenset()
        test = exogenous_test(self.pyomo, name)
        return frozenset(
            k for k, c in self._var(name, period).items() if test(c.index())
        )

    def freeze_inactive(self, period: str) -> None:
        freeze_by_cells(self, period)

    def free_unbounded(self, period: str, bounded: Collection[str]) -> None:
        free_by_cells(self, period, bounded)

    def seed_levels(self, period: str, prior: str) -> None:
        seed_by_cells(self, period, prior)

    def exogenous(self) -> frozenset[tuple[str, tuple]]:
        return frozenset(
            (name, k)
            for name in getattr(self.pyomo, "_exogenous_instruments", ())
            for k in self.exogenous_cells(name, "shock")
        )

    # ── what the build left on the model ───────────────────────────────────

    @property
    def residual_region(self) -> str:
        return self.pyomo._residual_region

    @property
    def base_calibrated(self) -> bool:
        return bool(getattr(self.pyomo, "_base_calibrated", False))

    @property
    def settled_seed(self) -> Mapping[str, Mapping[Any, Any]] | None:
        return getattr(self.pyomo, "_settled_seed", None)

    # ── the solve's inputs ─────────────────────────────────────────────────

    @property
    def staged(self) -> Staged | None:
        return self._staged

    def stage(self, closure: Any, params: Any, *, gtap_mode: bool, period: str) -> None:
        m = self.pyomo
        if getattr(m, "_residual_region", None) is None:
            m._residual_region = list(params.sets.r)[-1]
        m._gtap_mode = bool(gtap_mode)
        self._staged = Staged(closure, params, bool(gtap_mode), period)

    def record_solve(self, result: Mapping[str, Any]) -> None:
        self.last_solve = dict(result)
        self._solved_period = self._staged.period if self._staged else None

    def residual(self, period: str) -> float:
        if self.last_solve is None or self._solved_period != period:
            return math.nan
        r = self.last_solve.get("residual")
        return math.inf if r is None else float(r)

    # ── the solved point ───────────────────────────────────────────────────

    def walras_gap(self, period: str) -> float | None:
        """Read from ``eq_walras``, not from ``walras``: altertax fixes the variable
        at 0 and drops the row, so the variable says 0 at any point. The row is
        ``walras == gap``, so with ``walras`` at 0 its distance is the gap."""
        row = self._row("eq_walras", period)[()]
        walras = self._cell("walras", (), period)
        level = walras.value
        walras.set_value(0.0, skip_validation=True)
        try:
            return abs(pyo.value(row.body) - pyo.value(row.upper))
        finally:
            walras.set_value(level, skip_validation=True)

    def worst_row(self, period: str) -> tuple[str, float]:
        return worst_row(self.pyomo, period)

    def on_floor(self, period: str) -> tuple[str, ...]:
        return tuple(
            c.name
            for name in self.var_names()
            for c in self._var(name, period).values()
            if not c.fixed and at_floor(c.value, c.lb)
        )

    def sp_reference(
        self, closure: Any, params: Any, period: str, *, fresh: bool
    ) -> Reference:
        prep = self._reference_cache()
        if fresh:
            snap = prep.build(self.pyomo, params, closure)
        else:
            snap = prep.cached(self.pyomo, params, closure, period)
        return _as_reference(snap, period)

    def replicate_reference(
        self, closure: Any, params: Any, period: str, *, fresh: bool
    ) -> None:
        from equilibria.templates.gtap.period_model import apply_reference

        apply_reference(
            self, self.sp_reference(closure, params, period, fresh=fresh), period
        )

    def _reference_cache(self) -> Any:
        """The reference models of this run (``SPReferenceCache``, shared with other
        runs on the same ``params``)."""
        if self._preparer is None:
            from equilibria.templates.gtap.sp_reference import SPReferenceCache

            self._preparer = SPReferenceCache(residual_region=self.residual_region)
        return self._preparer

    # ── GTAP operations that are not cell edits ────────────────────────────

    def recalibrate_and_ava(self, period: str, prior: str, params: Any) -> int:
        return recalibrate_and_ava(self.pyomo, params, period, prior)

    def refresh_fisher_aggregates(self) -> None:
        from equilibria.templates.gtap.gtap_model_multiperiod import (
            GTAPMultiPeriodModel,
        )

        GTAPMultiPeriodModel.refresh_fisher_aggregates(self.pyomo)

    def solve_welfare_tail(self, period: str) -> int:
        return solve_welfare_tail(self.pyomo, period)

    def recompute_ifsub_report_vars(self, period: str, params: Any) -> int:
        return recompute_ifsub_report_vars(self.pyomo, params, period)

    def write_shock(self, shock: Mapping[str, Mapping[tuple, float]]) -> None:
        from equilibria.templates.gtap.shocks import apply_shock

        apply_shock(self.pyomo, shock)

    def write_default_tariff(self, *, gtap_mode: bool) -> None:
        from equilibria.templates.gtap.shocks import apply_default_tariff

        apply_default_tariff(self.pyomo, gtap_mode=gtap_mode)

    def shock_labels(self) -> list[str]:
        from equilibria.templates.gtap.shocks import shock_of

        return shock_of(self.pyomo)

    def check_endowment_shock_entered(self) -> None:
        from equilibria.templates.gtap.shocks import check_endowment_shock_entered

        check_endowment_shock_entered(self.pyomo)

    def debug_before_solve(self, period: str) -> None:
        from equilibria.templates.gtap.period_debug import debug_before_solve

        debug_before_solve(self.pyomo, period)
