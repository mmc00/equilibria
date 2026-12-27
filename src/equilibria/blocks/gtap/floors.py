"""The numeric floor the monolith applies to prices.

It is a domain rule, not a utility: the monolith does not let a price go below
`max(1e-8, 1e-3 * init)`, and the six blocks that declare price variables have to
apply THE SAME floor or the parity gate moves.

It lived copied word for word in the six (plus a seventh dead copy in
`closure.py`), with its two constants next to it: eighteen declarations for a
single rule. The bodies matched, but the docstrings had already diverged on the
provenance — three said monolith 5295-5356 and three 5298-5379 — which is how a
copy starts to drift before the number changes.

PROVENANCE (measured, not deduced): the monolith floor is in ONE place only,
`templates/gtap/gtap_model_equations.py:4454-4458`, with its constants named at
4450-4451 (`MIN_QUANTITY`, `GAMS_REL_LOWER_BOUND`). The three ranges the copies
cited (5295-5356, 5298-5379 and the 5298-5385 of
`blocks/gtap/__init__.py:77`) do NOT contain the floor: that area is equation
construction. The three references were stale.

KNOWN DIFFERENCE from the monolith, older than this module and deliberate: the
monolith does `continue` when `init <= 0` and leaves the variable WITHOUT a
bound; the blocks vectorize over the whole array, so those cells get
`PRICE_FLOOR_ABS`. The parity gate runs green with that difference.
"""

from __future__ import annotations

#: Absolute floor: no price goes below this, not even with init<=0.
PRICE_FLOOR_ABS = 1e-8

#: Floor relative to the initial value, for prices whose scale is not ~1.
PRICE_FLOOR_REL = 1e-3


def price_floor(init: float | None) -> float:
    """Monolith floor: max(1e-8, 1e-3*init) for init>0.

    `gtap_model_equations.py:4454-4458` (_set_relative_positive_lower_bound).
    """
    if init is None or init <= 0.0:
        return PRICE_FLOOR_ABS
    return max(PRICE_FLOOR_ABS, PRICE_FLOOR_REL * float(init))


__all__ = ["PRICE_FLOOR_ABS", "PRICE_FLOOR_REL", "price_floor"]
