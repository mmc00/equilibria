"""What a social accounting matrix must satisfy, for any model that reads one (MAR-330).

A SAM is a mapping ``(*row account, *column account) -> value``: what the column account
pays the row account. An account is one label (MANAGE) or a category and an element (PEP). The functions return one line per
problem; ``equilibria.babel.har.checks.stop`` raises them together.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

SAMKey = tuple[str, str, str, str]
Account = tuple[str, ...]

# The good SAMs of the repository balance to 8e-14 of the account (Costa Rica, in
# millions of colones) or exactly (PEP V2.0). The limit is the one of the GTAP bases,
# which lets through a SAM rounded to a few digits; PEP's calibration puts a gap up to
# this size in savings.
BALANCE_TOL = 1e-4  # gap over the larger total of the account
BALANCE_FLOOR = 1e-9  # gap over the largest account of the SAM: below it, rounding
SHOWN = 5  # accounts named in the message


def account(key: Account) -> str:
    return ".".join(key)


def repeated(labels: Iterable[tuple[str, ...]]) -> list[tuple[str, ...]]:
    """The labels that appear more than once, in order."""
    return [label for label, n in Counter(labels).items() if n > 1]


def sides(key: Account) -> tuple[Account, Account]:
    """The row and the column account of a cell."""
    half = len(key) // 2
    return key[:half], key[half:]


def not_numbers(values: Mapping[Any, float]) -> list[str]:
    return [
        f"the cell {account(sides(k)[0])} <- {account(sides(k)[1])} is not a number"
        for k, v in values.items()
        if not math.isfinite(v)
    ]


def unbalanced(values: Mapping[Any, float]) -> list[str]:
    """One line per account whose row and column totals differ, the largest gaps first,
    and the cell to look at when one wrong cell explains them all."""
    rows: defaultdict[Account, float] = defaultdict(float)
    cols: defaultdict[Account, float] = defaultdict(float)
    for key, value in values.items():
        row, col = sides(key)
        rows[row] += value
        cols[col] += value
    size = {a: max(abs(rows[a]), abs(cols[a])) for a in {*rows, *cols}}
    floor = BALANCE_FLOOR * max(size.values(), default=0.0)
    gap = {a: rows[a] - cols[a] for a in size}
    bad = [a for a in size if abs(gap[a]) > max(BALANCE_TOL * size[a], floor)]
    bad.sort(key=lambda a: (-abs(gap[a]), a))
    lines = [
        f"{account(a)} does not balance: it receives {rows[a]:,.6g} and pays "
        f"{cols[a]:,.6g}, {abs(gap[a]):,.6g} apart"
        for a in bad[:SHOWN]
    ]
    if len(bad) > SHOWN:
        lines.append(f"accounts that do not balance: {len(bad)}; the worst are above")
    if len(bad) == 2 and math.isclose(gap[bad[0]], -gap[bad[1]], rel_tol=1e-6):
        row, col = sorted(bad, key=lambda a: -gap[a])
        lines.append(
            f"one wrong cell explains both: {account(row)} <- {account(col)} is too "
            f"large, or {account(col)} <- {account(row)} too small, by {gap[row]:,.6g}"
        )
    return lines
