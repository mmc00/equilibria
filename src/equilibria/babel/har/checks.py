"""What a base read from HAR files must satisfy, for any model that reads one (MAR-330).

A reader takes cells by position, so a wrong file loads without a word and shows up later
as a strange result. A model says which headers it needs, over which sets, and which sums
must agree; the functions here look, and ``stop`` raises one ``ValueError`` that lists
everything wrong in the file. Values are compared as they are in the file, in millions of
dollars.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from equilibria.babel.har.symbols import HeaderArray

# Measured on the good bases and the updated bases of the recorded GEMPACK runs: 18 and
# 162 of GTAP v7, 19 and 83 of GTAP 6 and GTAPCOUR (3x3 to 65x10 and 20x76). HAR files are
# single precision: a gap above FLOOR is at most 2.4e-5 of its account (cif value of a
# flow of 120 million dollars); below it, up to 5.2e-5 (a flow of 50,000 dollars).
BALANCE_TOL = 1e-4  # gap over the larger side
BALANCE_FLOOR = 1e-3  # million dollars: a smaller gap is rounding


def check_members(
    members: Mapping[str, Sequence[str]],
    path: Path,
    subsets: Mapping[str, str] | None = None,
) -> None:
    """Every set has elements, none twice, and each of ``subsets`` is in its set."""
    problems = [f"no set {name}" for name, elements in members.items() if not elements]
    for name, elements in members.items():
        twice = sorted({e for e in elements if list(elements).count(e) > 1})
        if twice:
            problems.append(f"set {name} repeats {', '.join(twice)}")
    for name, whole in (subsets or {}).items():
        strangers = [e for e in members[name] if e not in members[whole]]
        if strangers:
            problems.append(f"{name} has {', '.join(strangers)}, not in {whole}")
    stop(path, problems)


def read_checked(
    headers: Mapping[str, HeaderArray],
    members: Mapping[str, Sequence[str]],
    path: Path,
    required: Mapping[str, str],
    optional: Mapping[str, str],
    may_be_negative: Iterable[str],
) -> dict[str, Any]:
    """The arrays, in double precision, once each has the shape, labels and sign it
    must. Stops here if one does not: the balances would only repeat it."""
    found = {name.upper(): header for name, header in headers.items()}
    arrays, problems = {}, []
    for name, spec in {**required, **optional}.items():
        header = found.get(name)
        if header is None:
            if name in required:
                problems.append(f"no header {name}")
            continue
        labels = [members[s] for s in spec.split()]
        wrong = _wrong_labels(header, spec.split(), labels)
        if wrong:
            problems.append(f"{name}: {wrong}")
            continue
        array = np.asarray(header.array, dtype=float)
        arrays[name] = array
        if not np.isfinite(array).all():
            cells = _cells(~np.isfinite(array), labels)
            problems.append(f"{name}{cells} is not a number")
        elif name not in may_be_negative and (array < 0).any():
            problems.append(f"{name}{_cells(array < 0, labels)} is negative")
    stop(path, problems)
    return arrays


def _wrong_labels(
    header: HeaderArray, spec: list[str], labels: list[Sequence[str]]
) -> str | None:
    """Why the cells of ``header`` are not those of the sets, or ``None``. The reader
    takes them by position, so another order gives one region the data of another."""
    want = tuple(len(e) for e in labels)
    if header.array.shape != want:
        return f"its size is {header.array.shape}, not {want} ({' x '.join(spec)})"
    if len(header.set_elements) != len(labels):
        return None  # written without labels: nothing to compare
    for name, have, elements in zip(spec, header.set_elements, labels, strict=True):
        if have and [h.strip().upper() for h in have] != [e.upper() for e in elements]:
            return (
                f"its {name} is {', '.join(have)}; sets.har says {', '.join(elements)}"
            )
    return None


def _cells(at: np.ndarray, labels: list[Sequence[str]]) -> str:
    """The first cell where ``at`` holds, and how many more there are."""
    where = np.argwhere(at)
    first = f"[{','.join(e[k] for e, k in zip(labels, where[0], strict=True))}]"
    return first if len(where) == 1 else f"{first} (and {len(where) - 1} more)"


def gaps(what: str, left: Any, right: Any, *labels: Sequence[str]) -> list[str]:
    """One line for an identity that does not hold, with its worst cell."""
    gap = np.abs(left - right)
    size = np.maximum(np.abs(left), np.abs(right))
    bad = gap > np.maximum(BALANCE_TOL * size, BALANCE_FLOOR)
    if not bad.any():
        return []
    worst = np.unravel_index(int(np.argmax(np.where(bad, gap, -1.0))), gap.shape)
    cell = ",".join(e[int(k)] for e, k in zip(labels, worst, strict=True))
    more = f" ({int(bad.sum())} cells are off)" if bad.sum() > 1 else ""
    return [
        f"{what} differ at [{cell}]: {left[worst]:,.3f} against {right[worst]:,.3f}, "
        f"{gap[worst]:,.3f} million dollars apart{more}"
    ]


def stop(path: Path, problems: list[str]) -> None:
    if problems:
        raise ValueError(f"{path}: the data are wrong\n  - " + "\n  - ".join(problems))
