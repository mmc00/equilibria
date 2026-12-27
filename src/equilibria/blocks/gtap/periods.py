"""The periods of the multiperiod model, like the ``loop(tsim)`` of GAMS compStat.

``base`` are the levels of cal.gms, ``check`` replicates the benchmark and ``shock``
carries the shock (and the ``@overwrite`` closure). It lives in ``blocks/`` so the
blocks and the templates read it without the blocks importing upward.
"""

from __future__ import annotations

BASE = "base"
CHECK = "check"
SHOCK = "shock"
PERIODS = (BASE, CHECK, SHOCK)


def as_key(k: object) -> tuple:
    """An index as a tuple (a scalar key ``k`` is ``(k,)``)."""
    return k if isinstance(k, tuple) else (k,)
