"""``results``: the view of a solved MANAGE exercise, levels by variable and year."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class ManageResults:
    """The levels of a solved exercise, in GAMS's solve units.

    ``tables[var]``: one ``DataFrame`` per variable, one column per period (``2014``,
    ``2015``), one row per cell, indexed by the cell's key (a ``MultiIndex`` for a
    key of several sets; one row for a scalar). ``summary``: one row per period with
    the solver ``code`` (``None`` for the calibrated year) and its ``residual``.
    In a terminal or a notebook the object shows its ``summary``.
    """

    tables: dict[str, pd.DataFrame]
    summary: pd.DataFrame

    def __repr__(self) -> str:
        return repr(self.summary)

    def _repr_html_(self) -> str:
        return self.summary.to_html()


def _index(keys: list[tuple]) -> pd.Index:
    if not keys or not keys[0]:
        return pd.RangeIndex(len(keys))
    if len(keys[0]) == 1:
        return pd.Index([k[0] for k in keys])
    return pd.MultiIndex.from_tuples(keys)


def results(ex: Any) -> ManageResults:
    """The levels of every variable in every period of a solved exercise ``ex``.

    Raises ``RuntimeError`` before ``ex.run()`` or after a run that raised.
    """
    if ex.model is None:
        raise RuntimeError("results: run the exercise first (ex.run())")
    codes = getattr(ex, "codes", None)
    if codes is None:
        raise RuntimeError(
            "results: the exercise's run did not finish (it raised); run it again"
        )
    periods = list(ex.recipe.names)
    tables: dict[str, pd.DataFrame] = {}
    for name in ex.model.var_names():
        by_period = {p: ex.model.values(name, p) for p in periods}
        keys = list(by_period[periods[0]])
        tables[name] = pd.DataFrame(
            {p: [by_period[p].get(k) for k in keys] for p in periods},
            index=_index(keys),
        )
    summary = pd.DataFrame(
        {
            "code": [codes.get(p, {}).get("code") for p in periods],
            "residual": [codes.get(p, {}).get("residual") for p in periods],
        },
        index=pd.Index(periods, name="period"),
    )
    return ManageResults(tables=tables, summary=summary)
