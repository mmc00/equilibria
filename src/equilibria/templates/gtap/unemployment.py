"""The unemployment closure of GTAP v7 (``ClosureConfig.unemp``) as ``@overwrite`` hooks.

GEMPACK's ``swap qe(f,r) = pebfactreal(f,r)``, the closure Burfisher's TBL65B writes by
hand: in the shock period the endowment ``aft[r,f]`` is free (``ShockBlock``) and a new
row fixes the real wage, ``pft[r,f] = pft0 * T(r)``, with ``T`` the Tornqvist index of
household prices (``ClosureBlock``). One unknown freed, one row added. The template
registers the hooks for one run (``GTAP.closure_scope``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from equilibria.blocks.gtap.overwrite import Hook


def check_fixed_real_wage(
    fixed_real_wage: Mapping[str, Sequence[str]], params: Any
) -> list[tuple[str, str]]:
    """The ``(region, factor)`` cells of ``fixed_real_wage`` in the data's spelling,
    or a ``ValueError`` naming a factor not in ENDW or a region not in REG."""
    factors = {f.lower(): f for f in params.sets.f}
    regions = {r.lower(): r for r in params.sets.r}
    cells = []
    for f, rs in fixed_real_wage.items():
        if f.lower() not in factors:
            raise ValueError(f"unemp: {f!r} is not in ENDW {list(params.sets.f)}")
        for r in rs:
            if r.lower() not in regions:
                raise ValueError(f"unemp: {r!r} is not in REG {list(params.sets.r)}")
            cells.append((regions[r.lower()], factors[f.lower()]))
    return cells


def unemployment_hooks(
    fixed_real_wage: Mapping[str, Sequence[str]], params: Any
) -> dict[type, dict[str, Hook]]:
    """The two hooks of the closure, by block class and hook name."""
    from pyomo.environ import value

    from equilibria.blocks.gtap import ClosureBlock, ShockBlock
    from equilibria.blocks.gtap.overwrite import ppriv_tornqvist

    cells = check_fixed_real_wage(fixed_real_wage, params)

    def unemp_free_endowment(b: Any) -> None:
        for cell in cells:
            b.endogenous("aft", cell)

    def unemp_real_wage(b: Any) -> None:
        for cell in cells:
            b.equation(
                "eq_wreal",
                cell,
                lambda m, r, f: (
                    m.pft[r, f] == value(m.pft[r, f]) * ppriv_tornqvist(m, r)
                ),
                domains=("r", "f"),
            )

    return {
        ShockBlock: {"unemp_free_endowment": unemp_free_endowment},
        ClosureBlock: {"unemp_real_wage": unemp_real_wage},
    }
