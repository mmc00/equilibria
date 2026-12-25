"""What the GAMS run of a MANAGE base must satisfy to be loaded (MAR-330).

MANAGE does not calibrate from its SAM: it reads the levels GAMS calibrated from it, and
the SAM is in the same GDX. So there are two things to look at: the SAM itself, and that
the 2014 levels are the ones of that SAM.

Two flows are not compared. ``x`` times ``p`` (output by good) and exports are in physical
units for the goods whose production GAMS was given in tonnes (``physProd``), so they are
not the value in the SAM. GAMS takes the pure profits of electricity technologies
(``p_rdProf``) out of its SAM after balancing it; Ghana has none, and a base with them
needs them added back here.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from equilibria.babel.har.checks import stop
from equilibria.babel.sam_checks import BALANCE_FLOOR, SHOWN, not_numbers, unbalanced

if TYPE_CHECKING:
    from equilibria.templates.manage.data import ManageData

Cells = Mapping[tuple[str, ...], float]

# The levels and the SAM of Ghana agree to 1e-12: both are GAMS's numbers of one run, so
# the limit is far below the one of a SAM's balance, which may be rounded.
SAME_TOL = 1e-6

SETS = ("is", "a", "i", "aa", "fp", "h", "entr", "gov", "row", "inst", "inv", "debt")
PARAMS = ("sam", "reScale", "reEscale", "usd", "inScale")
LEVELS = (
    "xa", "pa", "tpaf", "xfac", "pxfac_pretax", "facty", "xp", "pp", "xm", "pwm", "er",
    "transfers", "yh", "savH", "entrY", "debtNew", "debtPay", "gdpmp",
)  # fmt: skip

# (row set, column set): flows that cannot be negative. Taxes, transfers and savings can,
# and so can investment, which may carry the change in stocks.
NOT_NEGATIVE = {
    ("a", "i"): "a sale",
    ("i", "a"): "an intermediate use",
    ("fp", "a"): "a payment to a factor",
    ("i", "h"): "a household purchase",
    ("i", "gov"): "a public purchase",
    ("i", "row"): "an export",
    ("row", "i"): "an import",
}


def check_symbols(
    path: Path, sets: Iterable[str], params: Iterable[str], variables: Iterable[str]
) -> None:
    """Stop when the GDX lacks a symbol the checks read: it is not a MANAGE run."""
    problems = []
    for kind, needed, there in (
        ("set", SETS, sets),
        ("parameter", PARAMS, params),
        ("variable", LEVELS, variables),
    ):
        names = {n.lower() for n in there}
        problems += [f"it has no {kind} {n}" for n in needed if n.lower() not in names]
    stop(path, problems)


def check_manage(data: ManageData, path: Path) -> None:
    """Raise one ``ValueError`` with everything wrong in the data (GDP = 100,000)."""
    params = {k.lower(): v for k, v in data.params.items()}
    sets = {k.lower(): frozenset(e[0] for e in v) for k, v in data.sets.items()}
    sam = {k: v for k, v in params["sam"].items() if v != 0}
    if not sam:
        stop(path, ["its SAM is empty, or all its cells are zero"])
    problems = not_numbers(sam) + _not_levels(data)
    problems += [
        f"{a} is in the SAM and not in the set of accounts (is)"
        for a in sorted({a for k in sam for a in k} - sets["is"])
    ]
    problems += [
        f"{row} <- {col} is {what} and is negative: {v:,.6g}"
        for (row, col), v in sam.items()
        if v < 0
        for (rows, cols), what in NOT_NEGATIVE.items()
        if row in sets[rows] and col in sets[cols]
    ]
    stop(path, problems)
    stop(path, unbalanced(sam))
    stop(path, _not_the_sam(data, sam, sets))


def _not_levels(data: ManageData) -> list[str]:
    """Levels that are not numbers, and parameters that are not (an elasticity may be
    infinite, which is GAMS's perfect substitution)."""
    bad = [
        f"the 2014 level of {name}({', '.join(k)}) is not a number"
        for name, cells in data.base.items()
        for k, v in cells.items()
        if not math.isfinite(v)
    ]
    bad += [
        f"the parameter {name}({', '.join(k)}) is not a number"
        for name, cells in data.params.items()
        for k, v in cells.items()
        if math.isnan(v)
    ]
    return _first(bad)


def _first(lines: list[str]) -> list[str]:
    more = len(lines) - SHOWN
    return lines[:SHOWN] + ([f"and {more} more like these"] if more > 0 else [])


def _not_the_sam(
    data: ManageData, sam: Cells, sets: Mapping[str, frozenset[str]]
) -> list[str]:
    """One line per 2014 level that is not the flow of the SAM it was calibrated from."""
    base = {name.lower(): cells for name, cells in data.base.items()}
    level = lambda name: base.get(name, {})  # noqa: E731
    everyone = sets["is"]

    def block(rows: Collection[str], cols: Collection[str]) -> Cells:
        return {k: v for k, v in sam.items() if k[0] in rows and k[1] in cols}

    def total(cells: Cells, axis: int) -> Cells:
        out: defaultdict[tuple[str, ...], float] = defaultdict(float)
        for k, v in cells.items():
            out[(k[axis],)] += v
        return out

    factors: defaultdict[tuple[str, ...], float] = defaultdict(float)
    for (f, a, *vintage), v in level("xfac").items():
        if f in sets["fp"] and a in sets["a"]:
            price = level("pxfac_pretax").get((f, a, *vintage), 0.0)
            factors[f, a] += v * price
    rate = level("er").get((), 0.0)
    goods, activities = sets["i"], sets["a"]
    # Household and foreign debt; the one of the government has its own variables.
    lenders = sets["h"] | sets["row"]
    gdp = (
        sum(block(goods, everyone - activities - goods).values())
        - sum(block(sets["row"], goods).values())
    )  # fmt: skip
    pairs: list[tuple[str, Cells, Cells]] = [
        (
            "purchases (xa, pa, tpaf)",
            {
                k: v * level("pa").get(k[:1], 0.0) * (1 + level("tpaf").get(k, 0.0))
                for k, v in level("xa").items()
            },
            block(goods, sets["aa"]),
        ),
        (
            "payments to factors (xfac, pxfac_pretax)",
            factors,
            block(sets["fp"], activities),
        ),
        (
            "factor income (facty)",
            level("facty"),
            total(block(sets["fp"], activities), 0),
        ),
        (
            "costs of an activity (xp, pp)",
            {k: v * level("pp").get(k, 0.0) for k, v in level("xp").items()},
            total(block(everyone, activities), 1),
        ),
        (
            "imports (xm, pwm, er)",
            {k: v * level("pwm").get(k, 0.0) * rate for k, v in level("xm").items()},
            total(block(sets["row"], goods), 1),
        ),
        (
            "transfers (transfers)",
            level("transfers"),
            block(sets["inst"], sets["inst"]),
        ),
        (
            "household income (yh)",
            level("yh"),
            total(block(sets["h"], everyone), 0),
        ),
        (
            "household saving (savH)",
            level("savh"),
            total(block(sets["inv"] | sets["debt"], sets["h"]), 1),
        ),
        (
            "enterprise income (entrY)",
            level("entry"),
            total(block(sets["entr"], everyone), 0),
        ),
        (
            "new debt (debtNew)",
            {k: v for k, v in level("debtnew").items() if k[0] in lenders},
            total(block(sets["debt"], lenders), 1),
        ),
        (
            "interest received (debtPay)",
            {k: v for k, v in level("debtpay").items() if k[0] in lenders},
            total(block(lenders, sets["debt"]), 0),
        ),
        ("GDP (gdpmp)", level("gdpmp"), {(): gdp}),
    ]
    floor = BALANCE_FLOOR * max(abs(v) for v in sam.values())
    lines = []
    for what, model, matrix in pairs:
        bad = []
        for k in {*model, *matrix}:
            m, s = model.get(k, 0.0), matrix.get(k, 0.0)
            if abs(m - s) > max(SAME_TOL * max(abs(m), abs(s)), floor):
                bad.append((-abs(m - s), k, m, s))
        lines += _first(
            [
                f"{what}{' of ' + ' <- '.join(k) if k else ''}: the 2014 level is "
                f"{m:,.6g} and the SAM has {s:,.6g}"
                for _, k, m, s in sorted(bad)
            ]
        )
    return lines
