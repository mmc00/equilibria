"""Variables of MANAGE's groups E-G: free where GAMS leaves them free in the
solve year, fixed at their start elsewhere.

GAMS fixes a cell with ``.fx`` and, with ``holdfixed = 1``, reads it as a
number (``prepSolve.inc:117``). ``calibrate`` writes the free cells of each
variable a block of these groups declares as ``<var>_free`` (1 free, 0 fixed);
the lags ``<var>_lag`` are always fixed. A step that moves a fixed cell
(Task 9's ``advance_year``) must set the value and both bounds: a fixed cell
is ``lb == ub == start`` and setting a value does not move the bounds.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from equilibria.blocks._levels import LevelBlock
from equilibria.core.variables import Variable


def _start(block: LevelBlock, name: str, shape: tuple[int, ...]) -> np.ndarray:
    if name not in block.start:
        raise ValueError(f"block {block.name!r} needs the start of {name!r}")
    return np.broadcast_to(np.asarray(block.start[name], dtype=float), shape).copy()


def factor_use(block: LevelBlock, lag: str = "") -> Callable[[Any, str, str], Any]:
    """``use(m, node, activity)``: what the activity uses of a node of the production
    tree, GAMS's ``sum(v, xfac(node, a, v))``: one variable, or two with old and new
    capital (``vintages``). ``lag="_lag"``: last year's."""
    both = float(block.value("ifVint")) != 0

    def use(m: Any, n: str, a: str) -> Any:
        old = getattr(m, f"xfac{lag}")[n, a]
        return old + getattr(m, f"xfacNew{lag}")[n, a] if both else old

    return use


def declare(
    block: LevelBlock,
    variables: dict[str, Variable],
    name: str,
    domains: tuple[str, ...],
    shape: tuple[int, ...],
) -> None:
    """``name`` over ``domains``: free on ``<name>_free``, fixed elsewhere."""
    start = _start(block, name, shape)
    free = np.broadcast_to(block.value(f"{name}_free") != 0, shape)
    lower = np.where(free, -np.inf, start)
    upper = np.where(free, np.inf, start)
    _add(variables, name, domains, start, lower, upper)


def declare_lag(
    block: LevelBlock,
    variables: dict[str, Variable],
    name: str,
    domains: tuple[str, ...],
    shape: tuple[int, ...],
) -> None:
    """``<name>_lag``, last year's level of ``name``: fixed."""
    lag = f"{name}_lag"
    start = _start(block, lag, shape)
    _add(variables, lag, domains, start, start, start)


def _add(
    variables: dict[str, Variable],
    name: str,
    domains: tuple[str, ...],
    start: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> None:
    scalar = not domains
    variables[name] = Variable(
        name=name,
        value=np.atleast_1d(start) if scalar else start,
        domains=domains,
        domain="Reals",
        lower=float(lower) if scalar else lower,
        upper=float(upper) if scalar else upper,
    )
