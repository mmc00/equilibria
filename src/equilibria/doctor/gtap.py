"""Whether the GTAP v7 model is right on a dataset, with no other program to compare to.

Four properties the theory asks of any solved CGE model, measured in two runs on the
JAX backend (every tariff ``tm`` +10 %, and the numeraire ``pnum`` +10 %):

* calibration: the data are already an equilibrium, so the equations hold at the
  calibrated levels before any solve, and solving moves nothing;
* solution: every equation holds after the tariff shock;
* walras: the market the system leaves out clears too;
* homogeneity: when the numeraire rises 10 %, every price and value rises 10 % and no
  quantity moves.

They do not say the model has the right equations (a parity test against GEMPACK or
GAMS does); they say the ones it has are consistent with the data and each other.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import numpy as np

from equilibria.doctor.dependencies import MISSING, OK, WARN, Check

SHOCK_PCT = 10.0

# The limits sit about 5 to 10 times above the worst of 12 datasets (nus333 to 20x41,
# 657 to 394,559 equations), given at each.
CALIBRATION_TOL = 3e-5  # largest residual at the calibrated levels; worst 5.5e-6
MOVE_PCT = 1e-2  # largest move, % of the variable's largest level; worst 1.5e-3
SOLUTION_TOL = 1e-6  # largest residual after the shock; worst 9.9e-8
WALRAS_TOL = 1e-7  # gap over world income; worst 9.1e-9
HOMOGENEITY_TOL = 1e-5  # largest distance of a ratio from 1.1 or 1; worst 1.1e-6

#: A level below this share of its variable's largest is not compared: the solver's
#: tolerance is a large part of it.
TINY = 1e-9

# Written down from the theory, not read off a run: a price that did not move would
# otherwise pass as a quantity.
NOMINAL = frozenset(
    [
        "arent",
        "facty",
        "gdpmp",
        "mq_abs_sb",
        "mq_abs_ss",
        "mq_factr_sb",
        "mq_factr_ss",
        "mq_factw_sb",
        "mq_factw_ss",
        "mq_gdp_sb",
        "p_rai",
        "pa",
        "pabs",
        "pcons",
        "pd",
        "pe",
        "pefob",
        "pet",
        "pf",
        "pfa",
        "pfact",
        "pft",
        "pfy",
        "pg",
        "pgdpmp",
        "pi",
        "pigbl",
        "pm",
        "pmcif",
        "pmt",
        "pnd",
        "pp_rai",
        "ps",
        "psave",
        "ptmg",
        "pva",
        "pwfact",
        "pwmg",
        "px",
        "regy",
        "rsav",
        "savf",
        "yc",
        "yg",
        "yi",
        "ytax",
        "ytaxTot",
        "ytax_ind",
    ]
)
REAL = frozenset(
    [
        "chiSave",
        "chif",
        "dintx",
        "kapEnd",
        "kstock",
        "mintx",
        "mq_abs_bs",
        "mq_factr_bs",
        "mq_factw_bs",
        "mq_gdp_bs",
        "nd",
        "phi",
        "phip",
        "rgdpmp",
        "rorc",
        "rore",
        "rorg",
        "uh",
        "va",
        "x",
        "xaa",
        "xc",
        "xcshr",
        "xd",
        "xda",
        "xds",
        "xet",
        "xf",
        "xft",
        "xg",
        "xg_agg",
        "xi",
        "xiagg",
        "xigbl",
        "xma",
        "xmgm",
        "xmt",
        "xp",
        "xs",
        "xtmg",
        "xw",
        "xwmg",
        "ytaxshr",
        "zcons",
    ]
)

Levels = dict[tuple, float]


class _StartCamera:
    """Keeps the system of each solve at its starting point (``"newton_start"``)."""

    def __init__(self) -> None:
        self.at: dict[str, dict[str, Any]] = {}

    def shoot(self, point: str, model: Any, period: str | None, **extra: Any) -> None:
        if point == "newton_start":
            # a shock in steps starts more than once: the first is the period's
            self.at.setdefault(str(period), extra)


def check_gtap(
    data: str | os.PathLike | Any,
    closure: Any = None,
    *,
    residual_region: str | None = None,
    shock_steps: Sequence[float] | None = None,
) -> list[Check]:
    """The four checks of the GTAP v7 model on ``data``: what ``equilibria.gtap.load``
    takes, or parameters it returned.

    ``closure`` defaults to GTAP's standard one, with GEMPACK's unit elasticities;
    ``residual_region`` to the last region. ``shock_steps`` solves the tariff shock in
    steps, for a dataset where it does not solve in one."""
    from equilibria.gtap import GTAP, ClosureConfig, Exercise, gtap_static, load, shock

    params = load(data) if isinstance(data, (str, os.PathLike)) else data
    closure = closure or ClosureConfig.gtap_default(unit_sigma="gempack")

    def run(cells: Any, steps: Sequence[float] | None) -> tuple[Any, _StartCamera]:
        camera = _StartCamera()
        exercise = Exercise(
            GTAP(params, closure, residual_region=residual_region, backend="family"),
            gtap_static("gtap", solve_check=True, shock_steps=steps),
            shock=cells,
            camera=camera,
        )
        exercise.run()
        return exercise, camera

    tariffs = {(i, r): SHOCK_PCT for i in params.sets.i for r in params.sets.r}
    ex, camera = run(shock({"tm": tariffs}, params, closure), shock_steps)
    checks = [
        _calibration(ex, camera.at["check"]),
        _solution(ex),
        _walras(ex),
    ]
    ex, camera = run({"pnum": {(): SHOCK_PCT}}, None)
    return [*checks, _homogeneity(ex, camera.at.get("shock"))]


def _unsolved(name: str, ex: Any, period: str) -> Check | None:
    code = ex.codes[period]["code"]
    if code == "optimal":
        return None
    return Check(name, MISSING, f"not measured: the {period} period ended {code!r}")


def _calibration(ex: Any, start: dict[str, Any]) -> Check:
    name, off = "calibration", start["residual"]
    held = f"the equations hold within {off:.1e} at the data"
    fix = (
        "the data are not an equilibrium: look for flows that do not balance (costs "
        "against sales of an activity, supply against use of a commodity)"
    )
    if not off <= CALIBRATION_TOL:
        return Check(name, MISSING, f"{start['row']} is off by {off:.1e}", fix)
    if (bad := _unsolved(name, ex, "check")) is not None:
        return bad
    names = [n for n in ex.model.var_names() if n != "walras"]
    pct, cell = _largest_move(
        {n: ex.model.values(n, "base") for n in names},
        {n: ex.model.values(n, "check") for n in names},
    )
    moved = f"solving moves {cell} by {pct:.1e} % of its variable's largest level"
    if not pct <= MOVE_PCT:
        return Check(name, MISSING, moved, fix)
    return Check(name, OK, f"{held}; solving moves no level by more than {pct:.1e} %")


def _solution(ex: Any) -> Check:
    name = "solution"
    if (bad := _unsolved(name, ex, "shock")) is not None:
        return Check(
            name,
            MISSING,
            f"tariffs +{SHOCK_PCT:g} %: ended {ex.codes['shock']['code']!r}",
            "solve it in steps: check_gtap(data, shock_steps=(0.5, 1.0))",
        )
    off = ex.codes["shock"]["residual"]
    text = f"tariffs +{SHOCK_PCT:g} %: every equation holds within {off:.1e}"
    return Check(name, OK if off <= SOLUTION_TOL else MISSING, text)


def _walras(ex: Any) -> Check:
    name = "walras"
    if (bad := _unsolved(name, ex, "shock")) is not None:
        return bad
    world = sum(ex.model.values("regy", "shock").values())
    share = abs(ex.model.value("walras", (), "shock")) / world
    text = f"the market left out clears within {share:.1e} of world income"
    return Check(name, OK if share <= WALRAS_TOL else MISSING, text)


def _homogeneity(ex: Any, start: dict[str, Any] | None) -> Check:
    name = "homogeneity"
    for period in ("check", "shock"):
        if (bad := _unsolved(name, ex, period)) is not None:
            return bad
    assert start is not None  # the shock period solved, so its system was photographed
    unknowns: dict[str, set[str]] = {}
    for column in start["unknowns"]:
        unknowns.setdefault(column.split("[", 1)[0], set()).add(column)
    unknowns.pop("walras", None)  # zero before and after: it has no ratio
    m = ex.model
    before, after = {}, {}
    for var, columns in unknowns.items():
        old, new = m.values(var, "check"), m.values(var, "shock")
        free = [k for k in old if f"{var}[{','.join((*k, 'shock'))}]" in columns]
        before[var] = {k: old[k] for k in free}
        after[var] = {k: new[k] for k in free}
    return _compare_scaled(before, after)


def _compare_scaled(before: dict[str, Levels], after: dict[str, Levels]) -> Check:
    """Homogeneity from the levels before and after the numeraire rose."""
    name, factor = "homogeneity", 1.0 + SHOCK_PCT / 100.0
    worst, cell, n = 0.0, "", 0
    for var in sorted(set(before) & (NOMINAL | REAL)):
        want = factor if var in NOMINAL else 1.0
        keys, old, new = _comparable(before[var], after[var])
        if not keys:
            continue
        off = np.abs(new / old - want)
        n += len(keys)
        at = int(np.argmax(off))  # a NaN is the largest
        if not off[at] <= worst:
            worst, cell = float(off[at]), f"{var}{list(keys[at])}"
    if not worst <= HOMOGENEITY_TOL:
        return Check(
            name,
            MISSING,
            f"numeraire +{SHOCK_PCT:g} %: {cell} is off by {worst:.1e}",
            "a price or value must rise as much as the numeraire and a quantity must "
            "not move: look at the equation of that variable for a fixed money amount",
        )
    unknown = sorted(set(before) - NOMINAL - REAL)
    if unknown:
        return Check(
            name,
            WARN,
            f"not compared, neither in NOMINAL nor in REAL: {', '.join(unknown)}",
        )
    return Check(
        name,
        OK,
        f"numeraire +{SHOCK_PCT:g} %: prices rise with it and quantities stay, "
        f"within {worst:.1e} ({n:,} cells)",
    )


def _comparable(old: Levels, new: Levels) -> tuple[list[tuple], Any, Any]:
    """The cells of one variable that both periods have and are large enough to
    compare, with both levels."""
    keys = [k for k in old if k in new]
    a = np.array([old[k] for k in keys], dtype=float)
    b = np.array([new[k] for k in keys], dtype=float)
    keep = np.abs(a) > TINY * np.max(np.abs(a), initial=0.0)
    return [k for k, on in zip(keys, keep, strict=True) if on], a[keep], b[keep]


def _largest_move(old: dict[str, Levels], new: dict[str, Levels]) -> tuple[float, str]:
    """The largest change of a level, in % of its variable's largest one, and its cell.
    Not in % of itself: the data are single precision, so a flow of a few hundred
    dollars moves by a large part of itself."""
    worst, cell = 0.0, "nothing"
    for var, levels in old.items():
        keys, a, b = _comparable(levels, new[var])
        if not keys:
            continue
        off = 100.0 * np.abs(b - a) / np.abs(a).max()
        at = int(np.argmax(off))
        if not off[at] <= worst:
            worst, cell = float(off[at]), f"{var}{list(keys[at])}"
    return worst, cell
