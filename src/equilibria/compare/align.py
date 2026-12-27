"""Alignment: pairs the cells of A and B as the map says.

For each variable and each common period: it renames periods and elements (per set and
side), puts the dimensions of B in the order of A as ``dims`` says, and pairs by EXACT
tuple. It never sorts labels: the order of the dimensions is the one that was given, so two
sets with elements of the same name do not cross.

Cells absent from a GDX: GAMS does not write the records with level 0. On a side with
``Solution.absent_is_zero``, a cell that the other side has is 0 if the variable of that
side has some record in that period. So the domain of the variable is taken from the cells
of the OTHER side (not from the sets of the GDX): the sets need not be read, and no cell
appears outside the model of the other side. If the variable has no record in the period,
or the side is a dict or Pyomo, the cell stays unpaired.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from equilibria.compare.errors import MappingError
from equilibria.compare.mapping import Mapping, VariableMap
from equilibria.compare.solution import CellKey, Index, Solution


@dataclass(frozen=True)
class Aligned:
    """One aligned variable: pairs and unpaired cells (in the common periods)."""

    var: VariableMap
    pairs: list[tuple[CellKey, float, float]]  # ((period, indices), A, B)
    missing_in_a: dict[CellKey, float]  # in B (level of B), not in A
    missing_in_b: dict[CellKey, float]  # in A (level of A), not in B


def common_periods(
    a: Solution, b: Solution, mapping: Mapping
) -> tuple[list, list, list]:
    """(common, only in A, only in B), with the common names, in the order they appear."""
    pa = list(dict.fromkeys(mapping.period_name("a", p) for p in a.periods()))
    pb = list(dict.fromkeys(mapping.period_name("b", p) for p in b.periods()))
    return (
        [p for p in pa if p in pb],
        [p for p in pa if p not in pb],
        [p for p in pb if p not in pa],
    )


def _translate(
    sol: Solution, side: str, vm: VariableMap, mapping: Mapping, periods: set[str]
) -> dict[CellKey, float]:
    s = vm.side(side)
    if s.var in sol.skipped:
        raise MappingError(
            f"variable {vm.name!r}: {s.var!r} of {side} {sol.skipped[s.var]}"
        )
    if s.var not in sol.levels:
        raise MappingError(
            f"variable {vm.name!r}: {s.var!r} is not in {side} ({sol.origin})"
        )
    if sol.ndim[s.var] != len(s.dims):
        raise MappingError(
            f"variable {vm.name!r}: the dims of {side} {list(s.dims)} say "
            f"{len(s.dims)} dimensions; {s.var!r} has {sol.ndim[s.var]} (without period)"
        )
    order = [
        s.dims.index(d) for d in vm.a.dims
    ]  # position on this side of each common dim
    scales = _scales(sol, side, vm)
    out: dict[CellKey, float] = {}
    for (period, idx), val in sol.levels[s.var].items():
        val = val / scales(idx)
        p = mapping.period_name(side, period)
        if p not in periods:
            continue
        renamed = [
            mapping.element_name(side, d, e) for d, e in zip(s.dims, idx, strict=True)
        ]
        key: tuple[str, Index] = (p, tuple(renamed[i] for i in order))
        if key in out:
            raise MappingError(
                f"variable {vm.name!r}: two cells of {side} become {key} after the renaming"
            )
        out[key] = val
    return out


def _scales(sol: Solution, side: str, vm: VariableMap):
    """The function ``indices of the source -> product of the scales`` of the ``divide_by``
    of ``side``. A missing parameter or cell is an error: it never counts as 1.
    """
    s = vm.side(side)
    steps: list[Callable[..., float]] = []
    for sc in s.divide_by:
        if sc.param is None:
            steps.append(lambda idx, v=sc.value: v)
            continue
        if sc.param not in sol.params:
            raise MappingError(
                f"variable {vm.name!r}: {side} ({sol.origin}) has no parameter "
                f"{sc.param!r}, which divide_by needs (ask for it with params=)"
            )
        table = sol.params[sc.param]
        pos = [s.dims.index(d) for d in sc.dims]

        def step(idx: Index, table=table, pos=pos, name=sc.param) -> float:
            key = tuple(idx[i] for i in pos)
            if key not in table:
                raise MappingError(
                    f"variable {vm.name!r}: the parameter {name!r} of {side} has "
                    f"no cell {key}"
                )
            return table[key]

        steps.append(step)

    def product(idx: Index) -> float:
        out = 1.0
        for f in steps:
            out *= f(idx)
        return out

    return product


def _fill_absent(
    own: dict[CellKey, float], other: dict[CellKey, float], sol: Solution
) -> dict[CellKey, float]:
    """The cells of ``other`` that ``own`` lacks, at 0 if ``sol`` leaves out the zeros and
    the variable has records in that period (see the docstring of the module).
    """
    if not sol.absent_is_zero:
        return own
    with_records = {period for period, _ in own}
    filled = dict(own)
    for key in other:
        if key not in filled and key[0] in with_records:
            filled[key] = 0.0
    return filled


def align(
    a: Solution, b: Solution, mapping: Mapping, periods: set[str]
) -> list[Aligned]:
    """Aligns each variable of the map in ``periods`` (the common ones, already renamed; see
    :func:`common_periods`).
    """
    result = []
    for vm in mapping.variables:
        ta = _translate(a, "a", vm, mapping, periods)
        tb = _translate(b, "b", vm, mapping, periods)
        ca = _fill_absent(ta, tb, a)
        cb = _fill_absent(tb, ta, b)
        result.append(
            Aligned(
                vm,
                [(k, va, cb[k]) for k, va in ca.items() if k in cb],
                {k: v for k, v in cb.items() if k not in ca},
                {k: v for k, v in ca.items() if k not in cb},
            )
        )
    return result
