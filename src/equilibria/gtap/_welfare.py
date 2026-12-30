"""``welfare_decomposition`` of the GTAP v7 door: where each region's EV comes from."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from equilibria.gtap._results import _linear, solved_ev, solved_levels
from equilibria.templates.gtap.welfare_decomp import (
    COLUMNS,
    TAXES,
    TECHTYPES,
    VARS,
    Point,
    add_up,
)

_MILLION = 1e6  # regy is in US$ trillion, decomp.har in US$ million


class WelfarePath:
    """A camera that keeps the points of the shock's path for
    :func:`welfare_decomposition`: give it to the exercise of a recipe with
    ``shock_steps``, ``Exercise(..., gtap_static(shock_steps=(0.25, 0.5, 0.75, 1.0)),
    camera=path)``. A new run starts it over."""

    def __init__(self) -> None:
        self.shares: list[float] = []
        self.points: list[Point] = []

    def shoot(self, point: str, model: Any, period: str | None, **extra: Any) -> None:
        if period != "shock":
            return
        if point == "start":
            self.shares, self.points = [], []
        elif point == "shock step":
            from equilibria.templates.gtap.steps import after_shock_point

            after_shock_point(model)  # u, ug, us and the reported prices of this step
            self.shares.append(extra["share"])
            self.points.append(_point(model, "check", "shock"))


@dataclass
class WelfareDecomposition:
    """The EV of each region by source, in units of ``regy`` (as ``regional_ev``).

    ``summary``: one row per region; ``allocative`` (taxes), ``endowment`` (net of
    depreciation), ``technology``, ``population``, ``terms_of_trade`` and
    ``investment_saving`` are GEMPACK's columns of header ``A`` in ``decomp.har``;
    ``EV`` is ``regional_ev`` and ``residual`` the EV minus the six: the error of adding
    up along a path of ``steps`` steps. ``taxes``: the allocative effect by tax (GEMPACK's
    CTAX, header ``A2``). ``technology``: by kind of technical change (TECHTYPE).
    In a terminal or a notebook the object shows its ``summary``."""

    summary: pd.DataFrame
    taxes: pd.DataFrame
    technology: pd.DataFrame
    steps: int

    def __repr__(self) -> str:
        return repr(self.summary)

    def _repr_html_(self) -> str:
        return self.summary.to_html()

    def to_har(self, path: str | Path) -> None:
        """Write the headers ``A``, ``A2`` and ``C1`` of GEMPACK's ``decomp.har``, in US$
        million, for ViewHAR."""
        from equilibria.babel.har.symbols import HeaderArray
        from equilibria.babel.har.writer import write_har

        regions = [str(r) for r in self.summary.index]
        headers = {}
        for name, col_set, long_name, table in (
            ("A", "COLUMN", "EV Decomposition: Summary",
             self.summary[list(COLUMNS)].rename(columns=COLUMNS)),
            ("A2", "CTAX", "Allocative efficiency effect: by tax", self.taxes),
            ("C1", "TECHTYPE", "Technical change effect: by type", self.technology),
        ):  # fmt: skip
            headers[name] = HeaderArray(
                name=name,
                coeff_name="",
                long_name=long_name,
                array=table.to_numpy() * _MILLION,
                set_names=["REG", col_set],
                set_elements=[regions, list(table.columns)],
            )
        write_har(path, headers)


def _point(model: Any, pre: str, post: str) -> Point:
    shadow: dict = {}
    solved_ev(model, pre, post, shadow)
    return Point(solved_levels(model, VARS), shadow)


def welfare_decomposition(
    ex: Any, path: WelfarePath | None = None, *, pre: str = "check", post: str = "shock"
) -> WelfareDecomposition:
    """What taxes, endowments, technology, population, the terms of trade and the
    investment and saving prices contribute to the EV of each region, from ``pre`` to
    ``post`` of a solved exercise: ``E_EV_ALT`` of ``gtapv7.tab`` (section 11-5), which
    GEMPACK writes to ``decomp.har``.

    The contributions add up along the shock. With only ``ex`` the path is its two ends:
    enough for a small shock; ``residual`` shows when it is not. For a large one, solve
    the shock in steps and give the ``path`` that watched them (:class:`WelfarePath`):
    four steps divide the error by about 16.

    Raises ``RuntimeError`` when the exercise did not solve, ``NotImplementedError``
    under ``capFixDp`` (the saving share moves), and ``ValueError`` for a
    Johansen run (one linear step has no path) or a ``path`` that did not watch ``ex``'s
    shock to its end."""
    if ex.model is None:
        raise RuntimeError("welfare_decomposition: run the exercise first (ex.run())")
    ex.require_solved()
    if _linear(ex, post):
        raise ValueError(
            "welfare_decomposition: a Johansen run is one linear step, with no path to "
            "add up along; solve the shock with gtap_static(shock_steps=...)"
        )
    if getattr(ex.template.closure, "savf_flag", None) == "capFixDp":
        raise NotImplementedError(
            "welfare_decomposition: under capFixDp the saving share moves (dpsave), and "
            "GEMPACK's preference effect (CNTdpar) is not computed"
        )
    if path is None:
        points = [_point(ex.model, pre, post)]
    else:
        if (pre, post) != ("check", "shock"):
            raise ValueError("welfare_decomposition: a path goes from check to shock")
        if ex.camera is not path or not path.shares or path.shares[-1] != 1.0:
            raise ValueError(
                "welfare_decomposition: the path did not watch this exercise's shock to "
                "its end: Exercise(..., gtap_static(shock_steps=(0.25, 0.5, 0.75, 1.0)), "
                "camera=path)"
            )
        points = path.points
    regions = list(ex.template.params.sets.r)
    taxes, rest = add_up(points, ex.template.params, pre, post)
    ev = solved_ev(ex.model, pre, post)
    index = pd.Index(regions, name="REG")
    by_tax = pd.DataFrame([taxes[r] for r in regions], index=index)[list(TAXES)]
    by_rest = pd.DataFrame([rest[r] for r in regions], index=index)
    tech = by_rest[list(TECHTYPES)]
    summary = by_rest.assign(
        allocative=by_tax.sum(axis=1), technology=tech.sum(axis=1)
    )[list(COLUMNS)]
    total = summary.sum(axis=1)
    summary["EV"] = [ev[r] for r in regions]
    summary["residual"] = summary["EV"] - total
    return WelfareDecomposition(summary, by_tax, tech, len(points))
