"""Why Newton did not solve a period: where it is stuck, and what to try (MAR-370).

When a solve stalls, the Jacobian is close to singular and the last Newton step points
along the direction it cannot settle: on GTAP 10A the cosine between that step and the
singular vector of the Jacobian was above 0.99 in five points of six, 0.93 in the other. So the cells that want to move most, for their size,
say where the trouble is, at no cost:

* every cell of a country, thousands of times more than those of the others: its whole
  economy. The curve of solutions turned back there under ``capFlex`` (Nepal), so no
  number of steps gets past it;
* one commodity, with the rest of its countries still: that market (gas, whose imports
  replace each other with an elasticity of 34).

It says where, from the numbers, and what has worked there. It does not prove a cause.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: A country is stuck as a whole when the median of its cells moves at least this share
#: of what its worst commodity does. Measured: 0.6 to 0.8 (NPL, KGZ, TJK) against 0.005
#: to 0.008 (gas in the 3x3 with Uruguay).
WHOLE_ECONOMY = 0.1
#: Others are named with the worst one when they move at least this share of what it does.
ALSO = 0.1
#: An activity that sells less than the last of these (million dollars) is called tiny;
#: the first one above its sales is the ``drop_below`` offered.
TINY = (0.1, 1.0)
_NAMED = 3
_CELL = re.compile(r"(\w+)\[(.*)\]")


@dataclass(frozen=True)
class Stuck:
    """Where a solve is stuck. ``kind``: ``"economy"`` (``regions``), ``"market"``
    (``commodity`` in ``regions``) or ``"unknown"``."""

    kind: str
    regions: tuple[str, ...] = ()
    commodity: str = ""
    row: str = ""  # the equation that is furthest from holding
    off: float = 0.0  # by how much
    floors: tuple[str, ...] = field(default=())  # unknowns stopped at their lower bound


def _split(name: str) -> tuple[str, list[str]]:
    m = _CELL.fullmatch(name)
    return (m[1], m[2].split(",")) if m else (name, [])


def locate(
    step: np.ndarray | None,
    x: np.ndarray,
    x0: np.ndarray,
    f: np.ndarray,
    lb: np.ndarray,
    row_names: Sequence[Any],
    col_names: Sequence[Any],
    regions: Collection[str],
    commodities: Collection[str],
) -> Stuck:
    """Where the solve that ended at ``x`` (from ``x0``, residual ``f``) is stuck, from
    its last Newton ``step``."""
    size = np.where(np.isfinite(f), np.abs(f), np.inf)
    worst = int(np.argmax(size))
    row, off = str(row_names[worst]), float(size[worst])
    at = np.flatnonzero((lb > 0) & (x <= lb * 1.001) & (x0 > lb * 1.001))
    floors = tuple(str(col_names[i]) for i in at)
    unknown = Stuck("unknown", row=row, off=off, floors=floors)
    if step is None or not np.isfinite(step).all():
        return unknown
    regions, commodities = set(regions), set(commodities)
    by_region: dict[str, list[float]] = defaultdict(list)
    by_market: dict[tuple[str, str], list[float]] = defaultdict(list)
    move = np.abs(step) / np.maximum(np.maximum(np.abs(x), np.abs(x0)), 1e-12)
    for i in np.flatnonzero(x0 != 0):
        index = _split(str(col_names[i]))[1]
        r = next((k for k in index if k in regions), None)
        if r is None:
            continue
        by_region[r].append(float(move[i]))
        for c in commodities.intersection(index):
            by_market[r, c].append(float(move[i]))
    if not by_market:
        return unknown
    of_region = {r: float(np.median(v)) for r, v in by_region.items()}
    of_market = {k: float(np.median(v)) for k, v in by_market.items()}
    r, c = max(of_market, key=lambda k: of_market[k])
    top = of_market[r, c]
    if not top > 0:
        return unknown
    if of_region[r] >= WHOLE_ECONOMY * top:
        most = max(of_region.values())
        stuck = [k for k, v in of_region.items() if v >= ALSO * most]
        if len(stuck) == len(of_region) > 1:
            return unknown  # everything moves alike: it says nothing
        kind, c, rank = "economy", "", of_region
    else:
        stuck = [k for k, i in of_market if i == c and of_market[k, c] >= ALSO * top]
        kind, rank = "market", {k: of_market[k, c] for k in stuck}
    stuck.sort(key=lambda k: -rank[k])
    return Stuck(kind, tuple(stuck), c, row, off, floors)


def _few(names: Sequence[str]) -> str:
    more = f" and {len(names) - _NAMED} more" if len(names) > _NAMED else ""
    return ", ".join(names[:_NAMED]) + more


def explain(stuck: Stuck, params: Any, savf_flag: str) -> str:
    """``stuck`` in words, with what to try. ``params``: the ``GTAPParameters`` of the
    run; ``savf_flag``: the capital account of its closure."""
    out, where = [], _few(stuck.regions)
    if stuck.kind == "economy":
        out.append(
            f"The solver is stuck on the whole economy of {where}{_saving(stuck, params)}, "
            "not on one equation: the model may have no solution near there for the full "
            "change"
        )
        if savf_flag == "capFlex":
            out.append(
                "Foreign saving moves freely here (savf_flag='capFlex'). "
                "savf_flag='capFix' keeps it at its base value in real terms and may "
                "solve, but it is another assumption about investment, so another question"
            )
        out.append(
            "A smaller shock, or that country grouped with others, may solve too"
        )
    elif stuck.kind == "market":
        elasticity = max(
            (params.elasticities.esubm.get((r, stuck.commodity), 0.0)
             for r in stuck.regions),
            default=0.0,
        )  # fmt: skip
        out.append(
            f"The solver is stuck on one market, {stuck.commodity}, most of all in "
            f"{where} (elasticity between import sources: {elasticity:g})"
        )
        tiny = _tiny_sales(stuck, params)
        if tiny:
            out.append(tiny)
        out.append(
            "Shorter steps may solve it: gtap_static(shock_steps=(0.1, 0.2, ...)). So may "
            "that commodity grouped with another"
        )
    else:
        out.append(
            "The numbers do not say where the trouble is. Try a smaller shock, or "
            "gtap_static(shock_steps=(0.1, 0.2, ...))"
        )
    if stuck.floors:
        out.append(f"Stopped at the least value the model allows: {_few(stuck.floors)}")
    out.append(f"The equation furthest from holding is {stuck.row}, by {stuck.off:.1e}")
    return ". ".join(out) + "."


def _saving(stuck: Stuck, params: Any) -> str:
    """The foreign saving of a single region as a share of its spending, when large."""
    if len(stuck.regions) != 1:
        return ""
    r, b = stuck.regions[0], params.benchmark
    goods = params.sets.i
    spent = {
        u: sum(
            float(getattr(b, f"v{s}{u}p").get((r, i), 0.0)) for s in "dm" for i in goods
        )
        for u in "pgi"
    }
    foreign = spent["i"] - float(b.save.get(r, 0.0)) - float(b.vdep.get(r, 0.0))
    share = foreign / max(sum(spent.values()), 1e-30)
    return f" (foreign saving pays {share:.0%} of its spending)" if share > 0.1 else ""


def _tiny_sales(stuck: Stuck, params: Any) -> str:
    """The smallest activity that makes the commodity, in any region, when it is tiny."""
    sales: dict[tuple[str, str], float] = defaultdict(float)
    makes = set()
    for (r, a, i), v in params.benchmark.makb.items():
        sales[r, a] += float(v) * 1e6  # trillions in the model, millions here
        if i == stuck.commodity and v > 0:
            makes.add((r, a))
    if not makes:
        return ""
    r, a = min(makes, key=lambda k: sales[k])
    limit = next((t for t in TINY if sales[r, a] < t), None)
    if limit is None:
        return ""
    return (
        f"Its smallest producer, {a} in {r}, sells only {sales[r, a] * 1e6:,.0f} dollars: "
        f"load(..., drop_below={limit:g}) leaves out the activities under {limit:g} "
        "million dollars and balances the accounts again"
    )
