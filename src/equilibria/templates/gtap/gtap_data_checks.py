"""What a GTAP v7 base must satisfy before it is calibrated (MAR-330).

The reader takes cells by position and leaves out a header it does not find, so a wrong
file used to load without a word and show up later as a check that leaves the data or as
a strange result. Each function here raises one ``ValueError`` that lists everything wrong
in its file: which account, in which cell and by how much.

The headers are compared as they are in the file, in millions of dollars. A flow that is
wrong only before (or after) tax still balances, at another tax rate: no check sees it.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from equilibria.babel.gdx.gdxdump import read_parameter_with_gdxdump
from equilibria.babel.gdx.reader import get_symbol, read_parameter_values
from equilibria.babel.har.checks import check_members, gaps, read_checked, stop
from equilibria.babel.har.symbols import HeaderArray

if TYPE_CHECKING:
    from equilibria.templates.gtap.gtap_sets import GTAPSets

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
    "ESBG": "REG", "ESBI": "REG", "RFLX": "REG", "ESBS": "MARG", "ESBC": "ACTS REG",
}  # fmt: skip
#: Transformation elasticities are written negative, and a CDE substitution parameter may
#: be.
ELASTICITIES_MAY_BE_NEGATIVE = frozenset({"ETRQ", "ETRE", "ESBQ", "SUBP"})

#: A GDX of standard_gtap_7 writes the flows with the names above and the elasticities
#: with these. SUBPAR is required here: the GDX loader has no warning for its absence.
GDX_NAMES = {
    "ESBD": "ESUBD", "ESBM": "ESUBM", "ESBV": "ESUBVA", "ESBT": "ESUBT",
    "INCP": "INCPAR", "SUBP": "SUBPAR", "ESBQ": "ESUBQ", "ETRQ": "ETRAQ",
    "ETRE": "ETRAE", "ESBG": "ESUBG", "ESBI": "ESUBI", "RFLX": "RORFLEX",
    "ESBS": "ESUBS", "ESBC": "ESUBC",
}  # fmt: skip
GDX_ELASTICITIES = {
    GDX_NAMES[h]: spec
    for h, spec in {**ELASTICITIES, "SUBP": OPTIONAL_ELASTICITIES["SUBP"]}.items()
}
GDX_OPTIONAL_ELASTICITIES = {
    GDX_NAMES[h]: spec for h, spec in OPTIONAL_ELASTICITIES.items() if h != "SUBP"
}


def check_sets(sets: GTAPSets, path: Path) -> None:
    """The sets every header is read with."""
    check_members(_members(sets), path, subsets={"MARG": "COMM"})


def check_elasticities(
    headers: Mapping[str, HeaderArray], sets: GTAPSets, path: Path
) -> None:
    """The elasticities are all there, for the sets of the base, and have their sign."""
    read_checked(
        headers, _members(sets), path,
        ELASTICITIES, OPTIONAL_ELASTICITIES, ELASTICITIES_MAY_BE_NEGATIVE,
    )  # fmt: skip


def check_basedata(
    headers: Mapping[str, HeaderArray], sets: GTAPSets, path: Path
) -> None:
    """The flows are all there, for the sets of the base, have their sign, and balance."""
    names = _members(sets)
    v = read_checked(headers, names, path, FLOWS, OPTIONAL_FLOWS, MAY_BE_NEGATIVE)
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
        *gaps(
            "costs of an activity (VDFP + VMFP + EVFP) and its sales (MAKS)",
            uses["P"].sum(0) + v["EVFP"].sum(0),
            v["MAKS"].sum(0),
            acts, reg,
        ),
        *gaps(
            "supply of a commodity (MAKB) and its uses (VDFB, VDPB, VDGB, VDIB, VXSB, VST)",
            v["MAKB"].sum(1),
            v["VDFB"].sum(1) + v["VDPB"] + v["VDGB"] + v["VDIB"]
            + v["VXSB"].sum(2) + to_margins,
            comm, reg,
        ),
        *gaps(
            "imports of a commodity (VMSB) and their uses (VMFB, VMPB, VMGB, VMIB)",
            v["VMSB"].sum(1),
            v["VMFB"].sum(1) + v["VMPB"] + v["VMGB"] + v["VMIB"],
            comm, reg,
        ),
        *gaps(
            "cif value of a trade flow (VCIF) and its fob value plus margins (VFOB + VTWR)",
            v["VCIF"],
            v["VFOB"] + v["VTWR"].sum(0),
            comm, reg, reg,
        ),
        *gaps(
            "transport margins supplied (VST) and used (VTWR)",
            v["VST"].sum(1),
            v["VTWR"].sum((1, 2, 3)),
            marg,
        ),
        *gaps(
            "saving of the world (SAVE + VDEP) and its investment (VDIP + VMIP)",
            (v["SAVE"] + v["VDEP"]).sum(keepdims=True),
            (v["VDIP"] + v["VMIP"]).sum(keepdims=True).reshape(1),
            ["world"],
        ),
        *gaps(
            "income of a region (EVFP - VDEP + taxes) and its spending and saving "
            "(VDPP, VMPP, VDGP, VMGP, SAVE)",
            v["EVFP"].sum((0, 1)) - v["VDEP"] + taxes,
            spending + v["SAVE"],
            reg,
        ),
    ]  # fmt: skip
    stop(path, problems)


def check_elasticities_gdx(
    gdx_data: dict[str, Any], sets: GTAPSets, path: Path
) -> dict[str, HeaderArray]:
    """``check_elasticities`` for a GDX file; gives its parameters back under the names
    of the HAR headers, for the loader the two formats share."""
    specs = {**GDX_ELASTICITIES, **GDX_OPTIONAL_ELASTICITIES}
    names = _members(sets)
    headers = _gdx_headers(gdx_data, specs, names, path)
    read_checked(
        headers, names, path,
        GDX_ELASTICITIES, GDX_OPTIONAL_ELASTICITIES,
        {GDX_NAMES[h] for h in ELASTICITIES_MAY_BE_NEGATIVE},
    )  # fmt: skip
    return {har: headers[gdx] for har, gdx in GDX_NAMES.items() if gdx in headers}


def check_basedata_gdx(
    gdx_data: dict[str, Any], sets: GTAPSets, path: Path
) -> dict[str, HeaderArray]:
    """``check_sets`` and ``check_basedata`` for a GDX file; gives its parameters back as
    headers, for the loader the two formats share."""
    check_sets(sets, path)
    specs = {**FLOWS, **OPTIONAL_FLOWS}
    headers = _gdx_headers(gdx_data, specs, _members(sets), path)
    check_basedata(headers, sets, path)
    return headers


def _gdx_headers(
    gdx_data: dict[str, Any],
    specs: Mapping[str, str],
    members: Mapping[str, list[str]],
    path: Path,
) -> dict[str, HeaderArray]:
    """The parameters of a GDX file as arrays over the sets of the base. GDX keeps the
    labels of each cell and leaves out the zeros, so an absent cell is a zero, and a cell
    outside the sets, which the model would never read, is an error."""
    headers, problems = {}, []
    written = {s["name"].upper(): s["name"] for s in gdx_data.get("symbols", [])}
    for name, spec in specs.items():
        symbol = get_symbol(gdx_data, name)
        if symbol is None:
            other = written.get(name)
            if other:
                problems.append(f"{name} is written {other}: it must be in capitals")
            continue
        labels = [members[s] for s in spec.split()]
        try:
            values = read_parameter_values(gdx_data, name)
        except ValueError:
            values = {}
        if not values and symbol.get("records"):
            values = read_parameter_with_gdxdump(path, name)
            if not values:
                problems.append(f"{name} cannot be read")
                continue
        places = [{e: k for k, e in enumerate(elements)} for elements in labels]
        array = np.zeros([len(elements) for elements in labels])
        strangers = []
        for key, value in values.items():
            cell = key if isinstance(key, tuple) else (key,)
            at = [place.get(e) for place, e in zip(places, cell, strict=False)]
            if len(cell) != len(labels) or None in at:
                strangers.append(",".join(cell))
            else:
                array[tuple(at)] = value
        if strangers:
            more = f" (and {len(strangers) - 1} more)" if len(strangers) > 1 else ""
            problems.append(
                f"{name}[{strangers[0]}]{more} is not in the sets ({' x '.join(spec.split())})"
            )
        headers[name] = HeaderArray(name, name, name, array, spec.split(), labels)
    stop(path, problems)
    return headers


def _members(sets: GTAPSets) -> dict[str, list[str]]:
    return {
        "REG": list(sets.r),
        "COMM": list(sets.i),
        "ACTS": list(sets.a),
        "ENDW": list(sets.f),
        "MARG": list(sets.marg),
    }
