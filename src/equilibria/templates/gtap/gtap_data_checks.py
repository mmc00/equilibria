"""What a GTAP v7 base must satisfy before it is calibrated (MAR-330).

The reader takes cells by position and leaves out a header it does not find, so a wrong
file used to load without a word and show up later as a check that leaves the data or as
a strange result. Each function here raises one ``ValueError`` that lists everything wrong
in its file: which account, in which cell and by how much.

The headers are compared as they are in the file, in millions of dollars. A flow that is
wrong only before (or after) tax still balances, at another tax rate: no check sees it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from equilibria.babel.har.symbols import HeaderArray
    from equilibria.templates.gtap.gtap_sets import GTAPSets

# Measured on 18 good bases (nus333, 9x10 and GTAP 10A from 3x3 to 65x10 and 20x76) and
# the 162 updated bases of the recorded GEMPACK runs. HAR files are single precision: a
# gap above FLOOR is at most 1.2e-5 of its account; below it, up to 5.2e-5 (a flow of
# 50,000 dollars).
BALANCE_TOL = 1e-4  # gap over the larger side
BALANCE_FLOOR = 1e-3  # million dollars: a smaller gap is rounding

#: The headers of ``basedata.har`` the model cannot do without, and their sets. FBEP,
#: FTRV and POP are optional: nus333 and GEMPACK's updated bases do not have them.
FLOWS = {
    "VDFP": "COMM ACTS REG", "VMFP": "COMM ACTS REG",
    "VDFB": "COMM ACTS REG", "VMFB": "COMM ACTS REG",
    "MAKB": "COMM ACTS REG", "MAKS": "COMM ACTS REG",
    "EVFP": "ENDW ACTS REG", "EVFB": "ENDW ACTS REG", "EVOS": "ENDW ACTS REG",
    "VDPP": "COMM REG", "VMPP": "COMM REG", "VDPB": "COMM REG", "VMPB": "COMM REG",
    "VDGP": "COMM REG", "VMGP": "COMM REG", "VDGB": "COMM REG", "VMGB": "COMM REG",
    "VDIP": "COMM REG", "VMIP": "COMM REG", "VDIB": "COMM REG", "VMIB": "COMM REG",
    "VXSB": "COMM REG REG", "VFOB": "COMM REG REG",
    "VCIF": "COMM REG REG", "VMSB": "COMM REG REG",
    "VTWR": "MARG COMM REG REG", "VST": "MARG REG",
    "SAVE": "REG", "VDEP": "REG", "VKB": "REG",
}  # fmt: skip
OPTIONAL_FLOWS = {"FBEP": "ENDW ACTS REG", "FTRV": "ENDW ACTS REG", "POP": "REG"}
#: A region may dissave, and GTAP writes subsidies and net taxes with their sign.
MAY_BE_NEGATIVE = frozenset({"SAVE", "FBEP", "FTRV"})

#: The headers of the elasticities file that must be there; one left out would run with a
#: default nobody chose. SUBP is not here: its absence has its own warning.
ELASTICITIES = {
    "ESBD": "COMM REG", "ESBM": "COMM REG", "ESBV": "ACTS REG", "ESBT": "ACTS REG",
    "INCP": "COMM REG",
}  # fmt: skip
OPTIONAL_ELASTICITIES = {
    "SUBP": "COMM REG", "ESBQ": "COMM REG", "ETRQ": "ACTS REG", "ETRE": "ENDW REG",
    "ESBG": "REG", "ESBI": "REG", "RFLX": "REG", "ESBS": "MARG",
}  # fmt: skip
#: Transformation elasticities are written negative.
ELASTICITIES_MAY_BE_NEGATIVE = frozenset({"ETRQ", "ETRE", "ESBQ"})


def check_sets(sets: GTAPSets, path: Path) -> None:
    """The sets every header is read with."""
    members = _members(sets)
    problems = [f"no set {name}" for name, elements in members.items() if not elements]
    for name, elements in members.items():
        twice = sorted({e for e in elements if elements.count(e) > 1})
        if twice:
            problems.append(f"set {name} repeats {', '.join(twice)}")
    strangers = [m for m in members["MARG"] if m not in members["COMM"]]
    if strangers:
        problems.append(f"MARG has {', '.join(strangers)}, not in COMM")
    _stop(path, problems)


def check_elasticities(
    headers: Mapping[str, HeaderArray], sets: GTAPSets, path: Path
) -> None:
    """The elasticities are all there, for the sets of the base, and have their sign."""
    _read(
        headers, sets, path,
        ELASTICITIES, OPTIONAL_ELASTICITIES, ELASTICITIES_MAY_BE_NEGATIVE,
    )  # fmt: skip


def check_basedata(
    headers: Mapping[str, HeaderArray], sets: GTAPSets, path: Path
) -> None:
    """The flows are all there, for the sets of the base, have their sign, and balance."""
    v = _read(headers, sets, path, FLOWS, OPTIONAL_FLOWS, MAY_BE_NEGATIVE)
    names = _members(sets)
    comm, acts, reg, marg = (names[s] for s in ("COMM", "ACTS", "REG", "MARG"))

    to_margins = np.zeros((len(comm), len(reg)))
    for k, m in enumerate(marg):
        to_margins[comm.index(m)] += v["VST"][k]
    # intermediate and final use, at purchasers' (P) and basic (B) prices
    uses = {o: v[f"VDF{o}"] + v[f"VMF{o}"] for o in "PB"}
    final = {o: sum(v[f"V{s}{u}{o}"] for s in "DM" for u in "PGI") for o in "PB"}
    taxes = (
        (v["MAKB"] - v["MAKS"]).sum((0, 1))
        + (uses["P"] - uses["B"]).sum((0, 1))
        + (final["P"] - final["B"]).sum(0)
        + (v["VFOB"] - v["VXSB"]).sum((0, 2))
        + (v["VMSB"] - v["VCIF"]).sum((0, 1))
    )
    spending = sum(v[h].sum(0) for h in ("VDPP", "VMPP", "VDGP", "VMGP"))
    problems = [
        *_gaps(
            "costs of an activity (VDFP + VMFP + EVFP) and its sales (MAKS)",
            uses["P"].sum(0) + v["EVFP"].sum(0),
            v["MAKS"].sum(0),
            acts, reg,
        ),
        *_gaps(
            "supply of a commodity (MAKB) and its uses (VDFB, VDPB, VDGB, VDIB, VXSB, VST)",
            v["MAKB"].sum(1),
            v["VDFB"].sum(1) + v["VDPB"] + v["VDGB"] + v["VDIB"]
            + v["VXSB"].sum(2) + to_margins,
            comm, reg,
        ),
        *_gaps(
            "imports of a commodity (VMSB) and their uses (VMFB, VMPB, VMGB, VMIB)",
            v["VMSB"].sum(1),
            v["VMFB"].sum(1) + v["VMPB"] + v["VMGB"] + v["VMIB"],
            comm, reg,
        ),
        *_gaps(
            "cif value of a trade flow (VCIF) and its fob value plus margins (VFOB + VTWR)",
            v["VCIF"],
            v["VFOB"] + v["VTWR"].sum(0),
            comm, reg, reg,
        ),
        *_gaps(
            "transport margins supplied (VST) and used (VTWR)",
            v["VST"].sum(1),
            v["VTWR"].sum((1, 2, 3)),
            marg,
        ),
        *_gaps(
            "saving of the world (SAVE + VDEP) and its investment (VDIP + VMIP)",
            (v["SAVE"] + v["VDEP"]).sum(keepdims=True),
            (v["VDIP"] + v["VMIP"]).sum(keepdims=True).reshape(1),
            ["world"],
        ),
        *_gaps(
            "income of a region (EVFP - VDEP + taxes) and its spending and saving "
            "(VDPP, VMPP, VDGP, VMGP, SAVE)",
            v["EVFP"].sum((0, 1)) - v["VDEP"] + taxes,
            spending + v["SAVE"],
            reg,
        ),
    ]  # fmt: skip
    _stop(path, problems)


def _members(sets: GTAPSets) -> dict[str, list[str]]:
    return {
        "REG": list(sets.r),
        "COMM": list(sets.i),
        "ACTS": list(sets.a),
        "ENDW": list(sets.f),
        "MARG": list(sets.marg),
    }


def _read(
    headers: Mapping[str, HeaderArray],
    sets: GTAPSets,
    path: Path,
    required: Mapping[str, str],
    optional: Mapping[str, str],
    may_be_negative: Iterable[str],
) -> dict[str, Any]:
    """The arrays, in double precision, once each has the shape, labels and sign it
    must. Stops here if one does not: the balances would only repeat it."""
    found = {name.upper(): header for name, header in headers.items()}
    members = _members(sets)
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
    _stop(path, problems)
    return arrays


def _wrong_labels(
    header: HeaderArray, spec: list[str], labels: list[list[str]]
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


def _cells(at: np.ndarray, labels: list[list[str]]) -> str:
    """The first cell where ``at`` holds, and how many more there are."""
    where = np.argwhere(at)
    first = f"[{','.join(e[k] for e, k in zip(labels, where[0], strict=True))}]"
    return first if len(where) == 1 else f"{first} (and {len(where) - 1} more)"


def _gaps(what: str, left: Any, right: Any, *labels: list[str]) -> list[str]:
    """One line for an identity that does not hold, with its worst cell."""
    gap = np.abs(left - right)
    size = np.maximum(np.abs(left), np.abs(right))
    bad = gap > np.maximum(BALANCE_TOL * size, BALANCE_FLOOR)
    if not bad.any():
        return []
    worst = np.unravel_index(int(np.argmax(np.where(bad, gap, -1.0))), gap.shape)
    cell = ",".join(e[k] for e, k in zip(labels, worst, strict=True))
    more = f" ({int(bad.sum())} cells are off)" if bad.sum() > 1 else ""
    return [
        f"{what} differ at [{cell}]: {left[worst]:,.3f} against {right[worst]:,.3f}, "
        f"{gap[worst]:,.3f} million dollars apart{more}"
    ]


def _stop(path: Path, problems: list[str]) -> None:
    if problems:
        raise ValueError(f"{path}: the data are wrong\n  - " + "\n  - ".join(problems))
