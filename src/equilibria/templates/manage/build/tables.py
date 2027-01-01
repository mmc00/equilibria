"""Sparse tables for the calibration: a cell that is not there is 0, as in GAMS."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import Any

Key = tuple[str, ...]


class Table(dict[Key, float]):
    """Cells by key. A table of one index also takes the label alone: ``t["c-pdr"]``."""

    def __getitem__(self, key: Any) -> float:
        return self.get(key if isinstance(key, tuple) else (key,), 0.0)

    def __setitem__(self, key: Any, value: float) -> None:
        super().__setitem__(key if isinstance(key, tuple) else (key,), value)


def table(cells: Mapping[Any, Any] | Iterable[tuple[Any, Any]] = ()) -> Table:
    """A :class:`Table` with ``cells``, the zeros left out."""
    given: dict[Any, Any] = dict(cells)
    out = Table()
    for key, value in given.items():
        if value != 0:
            out[key] = value
    return out


def number(value: float) -> Table:
    """A table of no index."""
    return Table({(): value})


def ratio(value: float, by: float) -> float:
    """``value / by``, and 0 over 0."""
    return value / by if value else 0.0


def share(value: float, price: float, elasticity: float) -> float:
    """A CES or CET share: the quantity share times the relative price to the elasticity,
    or the value share with perfect substitution (``price`` is then of the good over the
    aggregate)."""
    if math.isinf(elasticity):
        return value * price
    return value * price**elasticity
