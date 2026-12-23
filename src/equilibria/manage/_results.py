"""results() of the manage door: 2015 (solved) against 2014 (calibrated)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import pandas as pd

from equilibria.templates.manage.shocks import sign_flips

log = logging.getLogger(__name__)

BASE, YEAR = "2014", "2015"
#: The summary's variables: real GDP and its deflator at market prices, the
#: consumer price index, and real total exports and imports (GAMS names).
SUMMARY: tuple[str, ...] = ("rgdpmp", "pgdpmp", "cpi", "rTotExp", "rtotimp")


@dataclass
class ManageResults:
    """A solved MANAGE year by variable.

    ``tables[var]``: one ``DataFrame`` per variable of the model, one row per
    cell (indexed by the model's key), columns ``2014``, ``2015`` and ``pct``
    (``100 * (2015 / 2014 - 1)``; ``NaN`` where 2014 is 0). ``summary``: the
    cells of :data:`SUMMARY`, the same columns. In a terminal or a notebook the
    object shows its ``summary``.
    """

    tables: dict[str, pd.DataFrame]
    summary: pd.DataFrame

    def __repr__(self) -> str:
        return repr(self.summary)

    def _repr_html_(self) -> str:
        return self.summary.to_html()


def _table(model: Any, name: str) -> pd.DataFrame:
    base, now = model.values(name, BASE), model.values(name, YEAR)
    keys = list(now)
    rows = [(base.get(k, math.nan), now[k]) for k in keys]
    index = pd.Index(["/".join(k) if k else name for k in keys], name="cell")
    out = pd.DataFrame(rows, index=index, columns=[BASE, YEAR])
    out["pct"] = [
        math.nan if b0 == 0 or math.isnan(b0) else 100 * (b1 / b0 - 1)
        for b0, b1 in rows
    ]
    return out


def results(ex: Any) -> ManageResults:
    """The tables and the macro summary of a run exercise (``ex.run()``). A free
    quantity or price whose 2014 level changes sign in 2015 is logged as a
    WARNING (``shocks.sign_flips``): the solve reached another root; raise
    ``Shock.steps``. Raises ``RuntimeError`` before ``ex.run()`` or when a period
    did not solve (``Exercise.require_solved``)."""
    if ex.model is None:
        raise RuntimeError("run the exercise first: ex.run()")
    ex.require_solved()
    model = ex.model
    tables = {name: _table(model, name) for name in model.var_names()}
    by_lower = {n.lower(): n for n in tables}
    summary = pd.concat(
        {n: tables[by_lower[n.lower()]] for n in SUMMARY if n.lower() in by_lower},
        names=["variable", "cell"],
    )
    flips = sign_flips(model, BASE, YEAR)
    if flips:
        shown = ", ".join(f"{v}{k} {a:.4g} -> {b:.4g}" for v, k, a, b in flips[:5])
        log.warning(
            "%d free quantities or prices change sign from %s to %s (%s): the "
            "solve reached another root; raise Shock.steps",
            len(flips), BASE, YEAR, shown,
        )  # fmt: skip
    return ManageResults(tables=tables, summary=summary)
