"""results() of the manage door: every year of a run against 2014 (calibrated)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import pandas as pd

from equilibria.templates.manage.shocks import sign_flips

log = logging.getLogger(__name__)

#: The summary's variables: real GDP and its deflator at market prices, the
#: consumer price index, and real total exports and imports (GAMS names).
SUMMARY: tuple[str, ...] = ("rgdpmp", "pgdpmp", "cpi", "rTotExp", "rtotimp")


@dataclass
class MANAGEResults:
    """A solved MANAGE run by variable.

    ``tables[var]``: one ``DataFrame`` per variable of the model, one row per
    cell (indexed by the model's key), one column per year from ``2014`` on, and
    ``pct``, the change from 2014 to the last year
    (``100 * (last / 2014 - 1)``; ``NaN`` where 2014 is 0). ``summary``: the
    cells of :data:`SUMMARY`, the same columns. In a terminal or a notebook the
    object shows its ``summary``.
    """

    tables: dict[str, pd.DataFrame]
    summary: pd.DataFrame

    def against(self, base: MANAGEResults) -> MANAGEResults:
        """What the policy does each year: this run against ``base``, another run of
        the same data, in percent (``100 * (this / base - 1)``). The same tables, with
        one column per year both runs have and no ``pct``; ``NaN`` where ``base`` is
        0. A variable only one run has (the emission tax's) is left out."""
        tables = {
            name: _gap(table, base.tables[name])
            for name, table in self.tables.items()
            if name in base.tables
        }
        return MANAGEResults(tables, _gap(self.summary, base.summary))

    def __repr__(self) -> str:
        return repr(self.summary)

    def _repr_html_(self) -> str:
        return self.summary.to_html()


def _gap(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    years = [c for c in a.columns if c != "pct" and c in b.columns]
    if not a.index.equals(b.index):
        raise ValueError("the two runs do not have the same cells (another base?)")
    below = b[years]
    return 100 * (a[years] / below.where(below != 0) - 1)


def _table(model: Any, name: str) -> pd.DataFrame:
    years = list(model.periods)
    by_year = [model.values(name, y) for y in years]
    keys = list(by_year[-1])
    index = pd.Index(["/".join(k) if k else name for k in keys], name="cell")
    out = pd.DataFrame(
        {
            y: [cells.get(k, math.nan) for k in keys]
            for y, cells in zip(years, by_year, strict=True)
        },
        index=index,
    )
    base = out[years[0]]
    out["pct"] = 100 * (out[years[-1]] / base.where(base != 0) - 1)
    return out


def results(ex: Any) -> MANAGEResults:
    """The tables and the macro summary of a run exercise (``ex.run()``), with every
    year it solved. A free quantity or price whose level changes sign from one year
    to the next is logged as a WARNING (``shocks.sign_flips``): the solve reached
    another root; raise ``Shock.steps``. Raises ``RuntimeError`` before ``ex.run()``
    or when a period did not solve (``Exercise.require_solved``)."""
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
    for prior, year in pairwise(model.periods):
        flips = sign_flips(model, prior, year)
        if flips:
            shown = ", ".join(f"{v}{k} {a:.4g} -> {b:.4g}" for v, k, a, b in flips[:5])
            log.warning(
                "%d free quantities or prices change sign from %s to %s (%s): the "
                "solve reached another root; raise Shock.steps",
                len(flips), prior, year, shown,
            )  # fmt: skip
    return MANAGEResults(tables=tables, summary=summary)
