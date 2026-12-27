"""How a variable is declared in a GTAP block.

Two ways, and the difference is the FLOOR: a price carries a relative floor cell
by cell (`floors.price_floor` over its init), a quantity carries a uniform
bound. That 8-line body was copied in the five blocks that declare variables
—two local helpers each, `_q` and `_price`, 10 definitions for 78 calls— plus a
loose copy in `kapEnd`.

It lived for a while inside `floors.py`, but `declare_quantity_var` applies no
floor: it was in a module named after the rule it does not use. Here the module
is named after what it does, and `floors` is again only the rule.

The vars with their OWN bound or domain (xft, kstock, dintx/mintx, xw, walras,
the Fisher aggregates) do not go through here and are declared by hand in their
block; `tests/blocks/gtap/test_floors.py` keeps the list with the reason for
each one.
"""

from __future__ import annotations

import numpy as np

from equilibria.blocks.gtap.floors import price_floor
from equilibria.core.variables import Variable


def declare_price_var(variables: dict, name: str, doms, init) -> None:
    """Declare a PRICE variable: relative floor cell by cell.

    The `lower` comes from `price_floor` applied over the init, so each cell
    carries its own floor. It was the same 8-line body copied in the five blocks
    that declare prices (38 calls), plus a loose copy in kapEnd.

    `otypes=[float]` is NOT decorative: without it, `np.vectorize` raises
    `ValueError` on an empty array, and `ptmg` is declared over the margins set
    (`_price("ptmg", ("m",), np.ones(nm))`). Today no dataset has that set empty
    (3, 5, 10 and 15 elements in the four of them), so it was latent, not a live
    failure.
    """
    variables[name] = Variable(
        name=name,
        value=init,
        domains=tuple(doms),
        domain="NonNegativeReals",
        lower=np.vectorize(price_floor, otypes=[float])(init),
        upper=float("inf"),
    )


def declare_quantity_var(
    variables: dict,
    name: str,
    doms,
    init,
    lower: float = 0.0,
    dom: str = "NonNegativeReals",
) -> None:
    """Declare a QUANTITY/LEVEL variable: uniform bound, no relative floor.

    The five blocks had this same body with THREE different signatures (some
    without `lower`, others without `dom`); the defaults here reproduce the
    three exactly, so no caller changes behavior.
    """
    variables[name] = Variable(
        name=name,
        value=init,
        domains=tuple(doms),
        domain=dom,
        lower=lower,
        upper=float("inf"),
    )


__all__ = ["declare_price_var", "declare_quantity_var"]
