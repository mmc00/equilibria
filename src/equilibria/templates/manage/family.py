"""MANAGE on the family (JAX) backend: the blocks' arrays, no Pyomo model.

The generic route (``build_arrays``, ``GenericFamilyPeriodModel``) with
MANAGE's closure, which is per cell: a cell is exogenous when the blocks hold
it (``lb == ub``, GAMS's ``.fx``), when GAMS holds it and the block leaves the
closure to the template, or when no row reads it. These are the cells
``MANAGE.period_model`` fixes on the Pyomo route, in the same order.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from equilibria.family.generic_arrays import build_arrays
from equilibria.family.generic_periods import GenericFamilyPeriodModel
from equilibria.family.periods import positions
from equilibria.solver.newton_family import _active_period, newton_family

Cell = tuple[str, tuple]
# prices near 1 and levels to 1e5 in the same rows and columns: both scaled
WHOLE_STEPS = newton_family(maxit=12, scaled=True, damped=False)
TRUST_REGION = newton_family(maxit=300, delta=100.0, stall=30, scaled=True)


class ManageFamilyPeriodModel(GenericFamilyPeriodModel):
    """``GenericFamilyPeriodModel`` whose exogenous cells are ``exogenous``
    (cells, not whole variables); ``manage_unread`` are those among them that no
    row reads. ``year_solver`` solves a year of it."""

    def __init__(
        self,
        *args: Any,
        exogenous: frozenset[Cell],
        unread: frozenset[Cell],
        **kw: Any,
    ) -> None:
        super().__init__(*args, **kw)
        self._exo = exogenous
        self.manage_unread = unread

    def year_solver(self, model: Any) -> str:
        """Whole Newton steps first; if they do not converge, or a quantity or price
        changes sign from last year, the trust region from the same start."""
        from equilibria.templates.manage.shocks import sign_flips

        t = _active_period(model)
        prior = model.periods[model.periods.index(t) - 1]
        ps = model.period_system(t)
        start = ps.x0()
        if WHOLE_STEPS(model) == "optimal":
            if not sign_flips(model, prior, t):
                return "optimal"
            model.write_back(ps, start)
        return TRUST_REGION(model)

    def exogenous(self) -> frozenset[Cell]:
        return self._exo


def cells_read(backend: Any) -> dict[str, np.ndarray]:
    """Per variable, the flat positions some recorded row reads."""
    seen: dict[str, set[int]] = {}
    for name in backend.records:
        table = backend._term_table(name, backend.records[name])
        names = list(table.vars)
        for b in table.buckets:
            for code, flat in zip(b.codes.ravel(), b.flats.ravel(), strict=True):
                seen.setdefault(names[code], set()).add(int(flat))
    return {n: np.array(sorted(s), dtype=np.intp) for n, s in seen.items()}


def build_family(
    model: Any, periods: tuple[str, ...], held: Callable[[str, tuple], bool]
) -> ManageFamilyPeriodModel:
    """The family period model of ``model`` over ``periods``; ``held(name, key)``
    says whether GAMS holds a cell the block declares free."""
    mp, backend, state = build_arrays(model, (), periods)
    read = cells_read(backend)
    exo: set[Cell] = set()
    unread: set[Cell] = set()
    for name in state.var_domains:
        v = mp.vars[name]
        keys = list(positions(v, periods[0]))
        # ``build_arrays`` lays a cell's periods next to each other
        first = slice(None, None, len(periods))
        fixed = np.asarray(v.lb[first] == v.ub[first])
        for flat in np.flatnonzero(~fixed).tolist():
            fixed[flat] = held(name, keys[flat])
        used = np.zeros(len(keys), dtype=bool)
        used[read.get(name, np.zeros(0, dtype=np.intp))] = True
        exo.update((name, keys[i]) for i in np.flatnonzero(fixed | ~used).tolist())
        unread.update((name, keys[i]) for i in np.flatnonzero(~fixed & ~used).tolist())
        every = np.repeat(fixed | ~used, len(periods))
        v.fixed[every] = True
        v.lb[every] = v.ub[every] = v.value[every]
    return ManageFamilyPeriodModel(
        mp,
        backend,
        state,
        periods,
        exogenous=frozenset(exo),
        unread=frozenset(unread),
    )
