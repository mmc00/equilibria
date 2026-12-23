"""GTAP 6.2 on the family (JAX) backend: the blocks' arrays, no Pyomo model.

The generic route (``build_arrays``, ``GenericFamilyPeriodModel``) with GTAP
6.2's closure, which is per cell and not per variable: the closure's exogenous
cells, the Divisia carry cells and the zero-data cells are fixed in every
period and are the model's exogenous cells, and the zero-data rows are never
activated. That is the Pyomo route's single-period model
(``Gtap6.period_model``) on arrays: there a fixed cell is exogenous and a
deactivated row is not reflected into the periods.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

from equilibria.family.generic_arrays import build_arrays
from equilibria.family.generic_periods import GenericFamilyPeriodModel
from equilibria.family.periods import positions

Cell = tuple[str, tuple]


class Gtap6FamilyPeriodModel(GenericFamilyPeriodModel):
    """``GenericFamilyPeriodModel`` whose exogenous cells are ``exogenous``
    (cells, not whole variables) and whose ``dead`` rows (family -> indices)
    stay inactive in every period."""

    def __init__(self, *args: Any, exogenous: frozenset[Cell],
                 dead: Mapping[str, frozenset[tuple]], **kw: Any) -> None:  # fmt: skip
        super().__init__(*args, **kw)
        self._exo = exogenous
        self._dead = {fam: _dead_positions(self.mp.rows[fam], cells, self.periods)
                      for fam, cells in dead.items()}  # fmt: skip

    def exogenous(self) -> frozenset[Cell]:
        return self._exo

    def activate_rows(self, period: str) -> None:
        super().activate_rows(period)
        for fam, at in self._dead.items():
            self.mp.rows[fam].active[at] = False

    def free_and_rows(self, period: str) -> tuple[int, int]:
        """Free cells and active rows of ``period`` with only its rows active."""
        free = sum(int((~v.fixed[v.period == period]).sum())
                   for v in self.mp.vars.values())  # fmt: skip
        rows = sum(int(r.active[r.period == period].sum())
                   for r in self.mp.rows.values())  # fmt: skip
        return free, rows


def _dead_positions(rows: Any, cells: Iterable[tuple],
                    periods: Iterable[str]) -> np.ndarray:  # fmt: skip
    out: list[int] = []
    for t in periods:
        table = positions(rows, t)
        out.extend(table[k] for k in cells if k in table)
    return np.array(out, dtype=np.intp)


Fix = tuple[str, tuple, float | None]


def build_family(
    model: Any,
    periods: tuple[str, ...],
    closure: Iterable[Fix],
    whole: Iterable[str],
    fixes: Iterable[Fix],
    dead: Iterable[tuple[str, tuple]],
) -> Gtap6FamilyPeriodModel:
    """The family period model of ``model`` over ``periods``, with the cells
    the single-period Pyomo model fixes, in its order: the ``closure`` cells,
    every cell of the ``whole`` variables, then ``fixes``; each
    ``(variable, index, value or None for its start)``, fixed in every period
    (a later fix of a cell sets its value again). The ``dead`` rows
    ``(family, index)`` are dropped. Raises unless the free cells and the rows
    of a period are as many."""
    mp, backend, state = build_arrays(model, (), periods)
    every = [(n, k, None) for n in whole for k in positions(mp.vars[n], periods[0])]
    exo: set[Cell] = set()
    for name, index, value in [*closure, *every, *fixes]:
        v = mp.vars[name]
        for t in periods:
            i = positions(v, t)[tuple(index)]
            if value is not None:
                v.value[i] = value
            v.fixed[i] = True
        exo.add((name, tuple(index)))
    gone: dict[str, set[tuple]] = {}
    for fam, index in dead:
        if fam in mp.rows and tuple(index) in positions(mp.rows[fam], periods[0]):
            gone.setdefault(fam, set()).add(tuple(index))
    pm = Gtap6FamilyPeriodModel(
        mp, backend, state, periods, exogenous=frozenset(exo),
        dead={f: frozenset(c) for f, c in gone.items()},
    )  # fmt: skip
    pm.activate_rows(periods[0])
    free, rows = pm.free_and_rows(periods[0])
    if free != rows:
        raise ValueError(f"family model: {free} free, {rows} rows")
    return pm
