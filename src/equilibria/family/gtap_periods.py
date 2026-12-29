"""``GTAPPeriodModel`` over ``MPArrays`` (ADR-0011): GTAP on the family backend.

The cell operations are ``FamilyPeriodModel``'s. The GTAP operations call the array
functions the old family route runs (``post_solve``, ``family.shock``,
``cross_period``), with the run context ``prepare_run`` made (``self.run``), so both
routes run the same code until the old one is deleted. No Pyomo model is built.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping
from itertools import repeat
from typing import Any

import numpy as np

from equilibria.core.run_check import RunCheck
from equilibria.family.labels import Positions, ProductKeys
from equilibria.family.mp_arrays import MPArrays
from equilibria.family.periods import (
    PERIODS,
    FamilyPeriodModel,
    paired_cells,
    positions,
)
from equilibria.family.why_stalled import Stuck, explain
from equilibria.templates.gtap.period_model import FLOOR_RTOL, Reference, Staged


class GTAPFamilyPeriodModel(FamilyPeriodModel):
    """``GTAPPeriodModel`` over ``self.mp``; ``self.run`` is the ``FamilyRun``."""

    def __init__(
        self, run: Any, mp: MPArrays, periods: tuple[str, ...] = PERIODS
    ) -> None:
        super().__init__(mp, periods)
        self.run = run
        self._staged: Staged | None = None
        self.last_solve: dict[str, Any] | None = None
        self._solved_period: str | None = None
        self.run_checks: dict[str, RunCheck] = {}
        self.stuck: Stuck | None = None  # the last solve, when it did not converge
        self.solved_share: float | None = None  # of the shock, by steps (strategies)

    # ── exogeneity ─────────────────────────────────────────────────────────

    def exogenous_cells(self, name: str, period: str) -> frozenset[tuple]:
        if name not in self.mp.exogenous or name not in self.mp.vars:
            return frozenset()
        cells = positions(self.mp.vars[name], period)
        libres = self.mp.endogenous_instrument_cells.get(name)
        if not libres:
            return frozenset(cells)
        from equilibria.templates.gtap.instruments import is_free_cell

        return frozenset(k for k in cells if not is_free_cell((*k, period), libres))

    def freeze_inactive(self, period: str) -> None:
        """``freeze_by_cells`` on the arrays: a mask per variable instead of a set of
        cells per (variable, period), so no ``positions`` table is built (on 20x41 the
        first call built 651 of them, 3.6 s of 4.4 on a Windows VM)."""
        mp = self.mp
        for name, v in mp.vars.items():
            exo = self._exogenous_mask(name)
            for t in self.periods:
                v.fixed[(v.period == t) & ~exo] = t != period
        for r in mp.rows.values():
            for t in self.periods:
                r.active[r.period == t] = t == period

    def _exogenous_mask(self, name: str) -> np.ndarray:
        """``exogenous_cells`` of every period, as a mask over the cells of ``name``."""
        n = len(self.mp.vars[name].keys)
        if name not in self.mp.exogenous:
            return np.zeros(n, dtype=bool)
        libres = self.mp.endogenous_instrument_cells.get(name)
        if not libres:
            return np.ones(n, dtype=bool)
        from equilibria.templates.gtap.instruments import is_free_cell

        return ~np.fromiter(
            (is_free_cell(k, libres) for k in self.mp.vars[name].keys),
            dtype=bool,
            count=n,
        )

    def free_unbounded(self, period: str, bounded: Collection[str]) -> None:
        """``free_by_cells`` on the arrays."""
        for name, v in self.mp.vars.items():
            if name not in bounded:
                sel = (v.period == period) & ~self._exogenous_mask(name)
                v.lb[sel] = -np.inf
                v.ub[sel] = np.inf

    def seed_levels(self, period: str, prior: str) -> None:
        """``seed_by_cells`` on the arrays: no mapping of a whole period, which on a
        40x50 took 20 s and was the highest memory of the run."""
        for name, v in self.mp.vars.items():
            to, source = paired_cells(v, period, prior)
            free = ~(self._exogenous_mask(name)[to] | v.fixed[to])
            v.value[to[free]] = v.value[source[free]]

    def exogenous(self) -> frozenset[tuple[str, tuple]]:
        return frozenset(
            (name, k)
            for name in self.mp.exogenous
            for k in self.exogenous_cells(name, "shock")
        )

    # ── what the build left on the arrays ──────────────────────────────────

    @property
    def residual_region(self) -> str:
        return self.run.residual_region

    @property
    def base_calibrated(self) -> bool:
        return bool(self.mp.base_calibrated)

    @property
    def settled_seed(self) -> Mapping[str, Mapping[Any, Any]] | None:
        return self.mp.settled_seed

    # ── the solve's inputs ─────────────────────────────────────────────────

    @property
    def staged(self) -> Staged | None:
        return self._staged

    def stage(self, closure: Any, params: Any, *, gtap_mode: bool, period: str) -> None:
        self.mp.gtap_mode = bool(gtap_mode)
        self._staged = Staged(closure, params, bool(gtap_mode), period)

    def record_solve(self, result: Mapping[str, Any]) -> None:
        self.last_solve = dict(result)
        self._solved_period = self._staged.period if self._staged else None

    def residual(self, period: str) -> float:
        if self.last_solve is None or self._solved_period != period:
            return math.nan
        r = self.last_solve.get("residual")
        return math.inf if r is None else float(r)

    def why_not_solved(self, period: str) -> str:
        """In words, where the last solve of ``period`` got stuck and what to try; empty
        when Newton did not run."""
        if self.stuck is None or self._solved_period != period:
            return ""
        why = explain(self.stuck, self.run.params, self.run.savf_flag)
        if period == "shock" and self.solved_share:
            why = f"It solved up to {self.solved_share:.1%} of the shock. {why}"
        return why

    # ── the solved point ───────────────────────────────────────────────────

    def walras_gap(self, period: str) -> float | None:
        """The level of ``walras``: this route keeps ``eq_walras`` in every solve (it
        refuses altertax), so the variable is the gap."""
        return self.value("walras", (), period)

    def worst_row(self, period: str) -> tuple[str, float]:
        """Newton solves the rows as equalities, so its residual is the worst row's;
        it keeps no name."""
        r = self.residual(period)
        return "", 0.0 if math.isnan(r) else r

    def on_floor(self, period: str) -> tuple[str, ...]:
        out = []
        for name, v in self.mp.vars.items():
            at = (v.period == period) & ~v.fixed & np.isfinite(v.lb) & (v.lb > 0.0)
            at &= v.value <= v.lb * (1.0 + FLOOR_RTOL)
            out += [f"{name}[{','.join(v.keys[i])}]" for i in np.flatnonzero(at)]
        return tuple(out)

    def sp_reference(
        self, closure: Any, params: Any, period: str, *, fresh: bool
    ) -> Reference:
        """``run.ref``, the reference ``prepare_run`` read once: the old family route
        uses it for every period (``fresh`` changes nothing here), so it is built
        once per run (``run.sp_reference``)."""
        if self.run.sp_reference is not None:
            return self.run.sp_reference
        fixed: dict[str, dict[tuple, float]] = {}
        bounds: dict[str, dict[tuple, tuple[float | None, float | None]]] = {}
        for name, sp in self.run.ref.vars.items():
            if sp.fixed.any():
                fixed[name] = {
                    sp.keys[i]: float(sp.value[i]) for i in np.flatnonzero(sp.fixed)
                }
            lo, hi = np.isfinite(sp.lb), np.isfinite(sp.ub)
            if (lo | hi).any():
                bounds[name] = {
                    sp.keys[i]: (
                        float(sp.lb[i]) if lo[i] else None,
                        float(sp.ub[i]) if hi[i] else None,
                    )
                    for i in np.flatnonzero(lo | hi)
                }
        self.run.sp_reference = Reference(fixed, bounds)
        return self.run.sp_reference

    def replicate_reference(
        self, closure: Any, params: Any, period: str, *, fresh: bool
    ) -> None:
        """``apply_reference`` on the arrays: ``run.ref`` and the period's cells are
        matched once per variable and period (``run.ref_positions``), then fixed
        and bounded by masks."""
        table = self._ref_table(period)
        for name, sp in self.run.ref.vars.items():
            v = self.mp.vars.get(name)
            if v is None or name not in table:
                continue
            src, dst = table[name]
            new = sp.fixed[src] & ~v.fixed[dst]
            v.value[dst[new]] = sp.value[src[new]]
            v.fixed[dst[new]] = True
            lo, hi = np.isfinite(sp.lb[src]), np.isfinite(sp.ub[src])
            v.lb[dst[lo]] = sp.lb[src[lo]]
            v.ub[dst[hi]] = sp.ub[src[hi]]

    def _ref_table(self, period: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """``{variable: (src, dst)}``: the reference cells this period has (``src``)
        and their positions (``dst``). Built once per run (``run.ref_positions``);
        with the run's ``CellIndex`` bound to the records' folder, kept there too
        (``table-ref-<period>.pkl``): the records' key covers the reference and the
        arrays' keys, so a warm run reads it."""
        cache = self.run.ref_positions
        if period not in cache:
            index = self.run.cell_index
            if index is None:
                cache[period] = self._build_ref_table(period)
            else:
                cache[period] = index.table(
                    self.run.backend,
                    ("ref_positions", period),
                    lambda: self._build_ref_table(period),
                    disk=f"ref-{period}",
                )
        return cache[period]

    def _build_ref_table(self, period: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        out = {}
        for name, sp in self.run.ref.vars.items():
            v = self.mp.vars.get(name)
            if v is None:
                continue
            table = positions(v, period)
            n = len(sp.keys)
            if (
                isinstance(table, Positions)
                and isinstance(table.cells, ProductKeys)
                and isinstance(sp.keys, ProductKeys)
                and table.cells.axes == sp.keys.axes
            ):
                out[name] = (
                    np.arange(n, dtype=np.int32),
                    table.array().astype(np.int32),
                )
                continue
            at = np.fromiter(map(table.get, sp.keys, repeat(-1, n)), np.intp, count=n)
            src = np.flatnonzero(at >= 0)
            out[name] = (src.astype(np.int32), at[src].astype(np.int32))
        return out

    # ── GTAP operations that are not cell edits ────────────────────────────

    def recalibrate_and_ava(self, period: str, prior: str, params: Any) -> int:
        raise NotImplementedError("family backend: altertax is not supported")

    def refresh_fisher_aggregates(self) -> None:
        from equilibria.family.cross_period import refresh_aggregates

        refresh_aggregates(self.run.cross, self.mp)

    def solve_welfare_tail(self, period: str) -> int:
        from equilibria.family.post_solve import solve_welfare_tail

        n, _ = solve_welfare_tail(self.mp, self.run.backend, self.run.state, period)
        return n

    def recompute_ifsub_report_vars(self, period: str, params: Any) -> int:
        from equilibria.family.post_solve import recompute_ifsub_report_vars

        return recompute_ifsub_report_vars(self.mp, params, self.run.state, period)

    def write_shock(self, shock: Mapping[str, Mapping[tuple, float]]) -> None:
        from equilibria.family.shock import apply_shock

        apply_shock(self.mp, self.run.backend, shock)

    def write_default_tariff(self, *, gtap_mode: bool) -> None:
        from equilibria.family.shock import apply_default_tariff

        apply_default_tariff(self.mp, self.run.backend)

    def shock_labels(self) -> list[str]:
        from equilibria.family.post_solve import shocked_cells

        return [
            f"{name}{tuple(k[:-1])}"
            for name in sorted(self.mp.exogenous)
            for k in shocked_cells(self.mp, name)
        ]

    def check_endowment_shock_entered(self) -> None:
        from equilibria.family.post_solve import check_endowment_shock_entered

        check_endowment_shock_entered(self.mp, self.run.backend, self.run.state)

    def debug_before_solve(self, period: str) -> None:
        return None
