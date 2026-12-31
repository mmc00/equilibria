"""Whether a model is right on a dataset, with no other program to compare to.

Four properties the theory asks of any solved CGE model, measured in two runs, a policy
shock and the numeraire 10 % higher:

* calibration: the data are already an equilibrium, so the equations hold at the
  calibrated levels before any solve, and solving moves nothing;
* solution: every equation holds after the shock;
* walras: the equation the system leaves out holds too;
* homogeneity: when the numeraire rises 10 %, every price and value rises 10 % and no
  quantity moves.

They do not say the model has the right equations (a parity test against GEMPACK or
GAMS does); they say the ones it has are consistent with the data and each other.
Nor does calibration see a wrong tax: a flow that is wrong only before (or after) tax
still balances, at another rate.

The checks are here; ``equilibria.doctor.cases`` says how to run each model and which
of its variables are money.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from equilibria.core.driver import NOT_SOLVED
from equilibria.doctor.dependencies import MISSING, OK, WARN, Check

NUMERAIRE_PCT = 10.0

# The limits sit about 5 to 10 times above the worst value measured on GTAP v7 over 12
# datasets (nus333 to 20x41, 657 to 394,559 equations), given at each.
CALIBRATION_TOL = 3e-5  # largest residual at the calibrated levels; worst 5.5e-6
MOVE_PCT = 1e-2  # largest move, % of the variable's largest level; worst 1.5e-3
SOLUTION_TOL = 1e-6  # largest residual after the shock; worst 9.9e-8
WALRAS_TOL = 1e-7  # gap over income; worst 9.1e-9
SAME_PCT = 1e-4  # two backends, % of the variable's largest level
HOMOGENEITY_TOL = 1e-5  # largest distance of a ratio from 1.1 or 1; worst 1.1e-6

#: A level below this share of its variable's largest is not compared: the solver's
#: tolerance is a large part of it.
TINY = 1e-9

Levels = Mapping[tuple, float]
Table = Mapping[str, Levels]


@dataclass(frozen=True)
class Classes:
    """The variables that scale with the numeraire (``nominal``) and those that do not
    (``real``). Written down from the theory, not read off a run: a price that did not
    move would otherwise pass as a quantity."""

    nominal: frozenset[str]
    real: frozenset[str]


@dataclass(frozen=True)
class Flight:
    """An exercise that ran; ``error`` is the message of a recipe that stops at a
    period that does not solve."""

    exercise: Any
    error: str | None = None

    @property
    def model(self) -> Any:
        return self.exercise.model

    @property
    def last(self) -> str:
        return self.model.periods[-1]

    def residual(self, period: str) -> float:
        return self.exercise.codes[period]["residual"]

    def unsolved(self, *periods: str) -> str | None:
        """Why the run is no answer at ``periods``, or ``None``."""
        if self.error is not None:
            return self.error
        for period in periods or (self.last,):
            code = self.exercise.codes[period]["code"]
            if code != "optimal":
                return f"the {period} period ended {code!r}"
        return None


def fly(exercise: Any) -> Flight:
    try:
        exercise.run()
    except RuntimeError as exc:
        return Flight(exercise, str(exc))
    return Flight(exercise)


def levels(model: Any, period: str) -> dict[str, dict[tuple, float]]:
    """Every endogenous level of ``period``."""
    fixed = model.exogenous()
    return {
        name: {k: v for k, v in model.values(name, period).items() if (name, k) not in fixed}
        for name in model.var_names()
    }  # fmt: skip


def not_measured(name: str, why: str) -> Check:
    """A property the model does not have, by design."""
    return Check(name, WARN, f"not measured: {why}")


def _failed(name: str, why: str) -> Check:
    return Check(name, MISSING, f"no answer to measure: {why}")


def calibration(
    flight: Flight, residual: float, base: Table, check: Table, row: str = ""
) -> Check:
    """``residual``: the largest of the equations at ``base``, the calibrated levels
    (``row`` names it, if the backend does); ``check``: the levels solved with no
    shock."""
    name = "calibration"
    fix = (
        "the data are not an equilibrium: look for flows that do not balance (costs "
        "against sales of an activity, supply against use of a commodity)"
    )
    if not residual <= CALIBRATION_TOL:
        what = row or "an equation"
        return Check(name, MISSING, f"{what} is off by {residual:.1e} at the data", fix)
    if (why := flight.unsolved("check")) is not None:
        return _failed(name, why)
    pct, cell = largest_move(base, check)
    if not pct <= MOVE_PCT:
        text = f"solving moves {cell} by {pct:.1e} % of its variable's largest level"
        return Check(name, MISSING, text, fix)
    return Check(
        name,
        OK,
        f"the equations hold within {residual:.1e} at the data; solving moves no "
        f"level by more than {pct:.1e} %",
    )


def solution(flight: Flight, shock: str, fix: str | None = None) -> Check:
    name = "solution"
    if (why := flight.unsolved()) is not None:
        return Check(name, MISSING, f"{shock}: {why}", fix or "")
    off = flight.residual(flight.last)
    text = f"{shock}: every equation holds within {off:.1e}"
    return Check(name, OK if off <= SOLUTION_TOL else MISSING, text)


def walras(flight: Flight, what: str, gap: Any) -> Check:
    """``gap()`` returns the gap of the equation the system leaves out, and the income
    it is measured against; ``what`` names it."""
    name = "walras"
    if (why := flight.unsolved()) is not None:
        return _failed(name, why)
    off, income = gap()
    share = abs(off) / abs(income)
    text = f"{what} within {share:.1e} of income"
    return Check(name, OK if share <= WALRAS_TOL else MISSING, text)


def same_point(
    one: Flight, other: Flight, who: str, skip: Collection[str] = ()
) -> Check:
    """Two runs of one exercise by different ways: a model whose equations hold at more
    than one point can solve well both times and answer differently. ``skip`` names what
    is zero but for the rounding."""
    name = "backends"
    for flight in (one, other):
        if (why := flight.unsolved()) is not None:
            return _failed(name, why)
    first, second = (
        {n: v for n, v in levels(f.model, f.last).items() if n not in skip}
        for f in (one, other)
    )
    pct, cell = largest_move(first, second)
    if not pct <= SAME_PCT:
        return Check(
            name,
            MISSING,
            f"{who} differ in {cell} by {pct:.1e} % of its variable's largest level",
            "the equations hold at more than one point: apply the shock in more steps",
        )
    return Check(name, OK, f"{who} reach the same solution, within {pct:.1e} %")


def every_year(flight: Flight, what: str) -> Check:
    """Each solved year of a run, by what the run measured in it (``run_checks``)."""
    name = "years"
    solved = [p for p, r in flight.exercise.codes.items() if r["code"] != NOT_SOLVED]
    if (why := flight.unsolved(*solved)) is not None:
        return Check(name, MISSING, f"{what}: {why}")
    found = [flight.model.run_checks[p] for p in solved]
    for c in found:
        if not c.worst_residual <= SOLUTION_TOL:
            text = f"{what}: {c.period}: {c.worst_row} is off by {c.worst_residual:.1e}"
            return Check(name, MISSING, text)
        if c.sign_changes:
            text = f"{what}: {c.period}: {c.sign_changes[0]} changed sign"
            return Check(name, MISSING, text)
    gap = max(abs(c.gap or 0.0) / abs(c.income) for c in found)
    if not gap <= WALRAS_TOL:
        return Check(name, MISSING, f"{what}: Walras is {gap:.1e} of income")
    off = max(c.worst_residual for c in found)
    return Check(
        name,
        OK,
        f"{what}: in each of {len(found)} years every equation holds within {off:.1e}, "
        f"Walras within {gap:.1e} of income, and no sign changes",
    )


def homogeneity(flight: Flight, before: Table, after: Table, classes: Classes) -> Check:
    """``before`` and ``after`` the numeraire rose ``NUMERAIRE_PCT``."""
    if (why := flight.unsolved()) is not None:
        return _failed("homogeneity", why)
    return compare_scaled(before, after, classes)


def compare_scaled(before: Table, after: Table, classes: Classes) -> Check:
    name, factor = "homogeneity", 1.0 + NUMERAIRE_PCT / 100.0
    said = f"numeraire +{NUMERAIRE_PCT:g} %"
    worst, cell, n, unknown = 0.0, "", 0, []
    for var in sorted(before):
        keys, old, new = _comparable(before[var], after[var])
        if not keys:
            continue
        if var not in classes.nominal | classes.real:
            unknown.append(var)
            continue
        want = factor if var in classes.nominal else 1.0
        off = np.abs(new / old - want)
        n += len(keys)
        at = int(np.argmax(off))  # a NaN is the largest
        if not off[at] <= worst:
            worst, cell = float(off[at]), _cell(var, keys[at])
    if not worst <= HOMOGENEITY_TOL:
        return Check(
            name,
            MISSING,
            f"{said}: {cell} is off by {worst:.1e}",
            "a price or value must rise as much as the numeraire and a quantity must "
            "not move: look at the equation of that variable for a fixed money amount",
        )
    if unknown:
        listed = ", ".join(unknown)
        return Check(name, WARN, f"not compared, neither nominal nor real: {listed}")
    if not n:
        return Check(name, MISSING, f"{said}: nothing to compare")
    return Check(
        name,
        OK,
        f"{said}: prices rise with it and quantities stay, within {worst:.1e} "
        f"({n:,} cells)",
    )


def _cell(var: str, key: Collection[str]) -> str:
    return f"{var}[{','.join(map(str, key))}]"


def _comparable(old: Levels, new: Levels) -> tuple[list[tuple], Any, Any]:
    """The cells of one variable that both periods have and are large enough to
    compare, with both levels."""
    keys = [k for k in old if k in new]
    a = np.array([old[k] for k in keys], dtype=float)
    b = np.array([new[k] for k in keys], dtype=float)
    size = np.abs(a)
    keep = size > TINY * np.nanmax(size, initial=0.0)
    return [k for k, on in zip(keys, keep, strict=True) if on], a[keep], b[keep]


def largest_move(old: Table, new: Table) -> tuple[float, str]:
    """The largest change of a level, in % of its variable's largest one, and its cell.
    Not in % of itself: the data are single precision, so a flow of a few hundred
    dollars moves by a large part of itself."""
    worst, cell = 0.0, "nothing"
    for var, cells in old.items():
        keys, a, b = _comparable(cells, new[var])
        if not keys:
            continue
        off = 100.0 * np.abs(b - a) / np.abs(a).max()
        at = int(np.argmax(off))
        if not off[at] <= worst:
            worst, cell = float(off[at]), _cell(var, keys[at])
    return worst, cell
