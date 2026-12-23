"""GEMPACK Command files and TABLO declarations, for any levels port.

A closure is the set of exogenous cells. GEMSIM builds it from the cmf in
order: every cell of each ``exogenous`` entry (a whole variable, or the cells
its arguments name: ``qo(ENDW_COMM,REG)``), then each ``swap A = B`` makes the
cells of ``A`` exogenous and those of ``B`` endogenous (``A`` must be
endogenous and ``B`` exogenous, cell for cell). ``endogenous`` lists are the
complement and are not read. A variable's cells come from its ``Variable``
statement in the TABLO file (``tablo_domains``), never from a typed table.

Sets the cmf defines are read in order before they are used:
``xset NAME # label # (e1, e2, ...);`` (elements of known sets, any case),
``xset NAME # label # = A - B;`` (A's elements not in B, in A's order) and
``xsubset NAME is subset of SET;`` (checked). Sets the TABLO defines from data
(``OLIG(i) > 0``) are the caller's, in ``sets``.

A shock line is ``shock <var>[(<arg>, ...)] = [uniform] <value>;``. An argument
is an element (any case, quoted or not, as GEMPACK) or a set name (every
element); no arguments means every cell. As in GEMSIM, a shock on an endogenous
cell, a cell shocked twice, and one value for several cells without
``uniform`` are errors. The meaning of a shock (percent, change) is the
template's.

Comments: ``! ...`` to the end of the line in a cmf; ``! ... !`` (possibly over
several lines) in a TABLO file.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from functools import cache
from itertools import product
from pathlib import Path, PureWindowsPath

import numpy as np

Cell = tuple[str, tuple[str, ...]]  # (variable, lower case; index)
Shocks = dict[str, dict[tuple[str, ...], float]]
Sets = Mapping[str, tuple[str, ...]]  # TABLO set name (upper case) -> elements


def cmf_statements(text: str) -> list[str]:
    """The statements of a cmf: ``!`` comments to the end of the line removed,
    split at ``;``, whitespace collapsed."""
    lines = [ln.split("!", 1)[0] for ln in text.splitlines()]
    return [" ".join(s.split()) for s in " ".join(lines).split(";") if s.strip()]


def tablo_statements(text: str) -> list[str]:
    """The statements of a TABLO file: ``! ... !`` comments (which may span
    lines) and ``#...#`` labels removed, split at ``;``, whitespace collapsed."""
    kept = "".join(part for k, part in enumerate(text.split("!")) if k % 2 == 0)
    kept = re.sub(r"#[^#]*#", " ", kept)
    return [" ".join(s.split()) for s in kept.split(";") if s.strip()]


_ALL = re.compile(r"\(\s*all\s*,\s*\w+\s*,\s*(\w+)\s*(?::[^)]*)?\)", re.I)
_QUAL = re.compile(r"^\((?!\s*all\s*,)[^)]*\)\s*", re.I)


@cache
def tablo_domains(tab: Path) -> dict[str, tuple[str, ...]]:
    """``{variable (lower case): its sets (upper case)}`` from every
    ``Variable`` statement of a TABLO file, qualifiers such as ``(change)`` or
    ``(orig_level=VOM)`` skipped."""
    out: dict[str, tuple[str, ...]] = {}
    for st in tablo_statements(Path(tab).read_text(errors="replace")):
        if not re.match(r"variable\b", st, re.I):
            continue
        rest = st[len("variable") :].strip()
        while _QUAL.match(rest):
            rest = _QUAL.sub("", rest, count=1)
        sets = tuple(s.upper() for s in _ALL.findall(rest))
        name = re.sub(r"^(\s*\(\s*all\s*,[^)]*\))*", "", rest, flags=re.I).strip()
        m = re.match(r"(\w+)", name)
        if m is None:
            raise ValueError(f"{tab}: cannot read the variable statement {st!r}")
        out[m.group(1).lower()] = sets
    return out


def cells(
    var: str,
    args: list[str],
    sets: Sets,
    domains: Mapping[str, tuple[str, ...]],
    what: str = "cmf",
) -> list[tuple[str, ...]]:
    """The cells ``var(args)`` names: an element (any case), a set name (every
    element of it, which must lie in the domain) or, with no arguments, every
    cell of the variable."""
    if var not in domains:
        raise ValueError(f"{what}: {var} is not a variable of the TABLO file")
    domain = domains[var]
    if not args:
        return list(product(*(sets[s] for s in domain)))
    if len(args) != len(domain):
        raise ValueError(f"{what}: {var} has {len(args)} arguments for {domain}")
    choices = []
    for arg, dom in zip(args, domain, strict=True):
        arg = arg.strip().strip('"')
        if arg.upper() in sets:
            if set(sets[arg.upper()]) - set(sets[dom]):
                raise ValueError(f"{what}: {var}: set {arg} is not in {dom}")
            choices.append(sets[arg.upper()])
            continue
        match = [e for e in sets[dom] if e.lower() == arg.lower()]
        if not match:
            raise ValueError(f"{what}: {var}: no element {arg!r} in {dom}")
        choices.append((match[0],))
    return list(product(*choices))


_REF = re.compile(r"^(\w+)\s*(?:\((.*)\))?$")
_SHOCK = re.compile(
    r"^shock\s+(\w+)\s*(?:\((.*?)\))?\s*=\s*(uniform\s+)?([-+]?[\d.eE+-]+)$", re.I
)
_SHOCK_FILE = re.compile(
    r"^shock\s+(\w+)\s*(?:\((.*?)\))?\s*=\s*file\s+(.+?)\s+header\s+\"?(\w+)\"?$",
    re.I,
)


def _shock_file(cmf: Path, name: str) -> Path:
    """The HAR file a shock reads: relative to the Command file, or, for an
    absolute path that is not here (a Windows path written on the VM), the
    file of that name next to the Command file."""
    raw = name.strip().strip('"')
    path = Path(raw)
    if not path.is_absolute() and PureWindowsPath(raw).anchor == "":
        return cmf.parent / path
    if path.is_absolute() and path.exists():
        return path
    return cmf.parent / PureWindowsPath(raw).name


def _ref_cells(
    ref: str, sets: Sets, domains: Mapping[str, tuple[str, ...]], what: str
) -> list[Cell]:
    m = _REF.match(ref.strip())
    if m is None:
        raise ValueError(f"{what}: cannot read {ref!r}")
    var, args = m.group(1).lower(), m.group(2)
    arglist = [a for a in (args or "").split(",") if a.strip()]
    return [(var, c) for c in cells(var, arglist, sets, domains, what)]


def _entries(body: str) -> list[str]:
    """The entries of an ``exogenous`` list: names, each with its optional
    ``(...)`` arguments (which may hold spaces)."""
    return re.findall(r"\w+\s*(?:\([^)]*\))?", body)


_XSET = re.compile(r"^xset\s+(\w+)\s*(?:#[^#]*#)?\s*(.*)$", re.I)
_XSUBSET = re.compile(r"^xsubset\s+(\w+)\s+is\s+subset\s+of\s+(\w+)$", re.I)


def _xset(st: str, known: dict[str, tuple[str, ...]], what: str) -> None:
    """Add the set an ``xset`` statement defines to ``known``."""
    m = _XSET.match(st)
    if m is None:
        raise ValueError(f"{what}: cannot read the xset")
    name, body = m.group(1).upper(), m.group(2).strip()
    if body.startswith("("):
        if not body.endswith(")"):
            raise ValueError(f"{what}: cannot read the elements")
        everyone = {e.lower(): e for els in known.values() for e in els}
        elements = []
        for raw in body[1:-1].split(","):
            low = raw.strip().strip('"').lower()
            if low not in everyone:
                raise ValueError(f"{what}: no element {raw.strip()!r} in any set")
            elements.append(everyone[low])
        new = tuple(elements)
    else:
        d = re.match(r"^=\s*(\w+)\s*-\s*(\w+)$", body)
        if d is None:
            raise ValueError(f"{what}: cannot read the set expression {body!r}")
        a, b = d.group(1).upper(), d.group(2).upper()
        for s in (a, b):
            if s not in known:
                raise ValueError(f"{what}: unknown set {s}")
        new = tuple(e for e in known[a] if e not in set(known[b]))
    if name in known and known[name] != new:
        raise ValueError(f"{what}: {name} is already a set, with other elements")
    known[name] = new


def _xsubset(st: str, known: Mapping[str, tuple[str, ...]], what: str) -> None:
    m = _XSUBSET.match(st)
    if m is None:
        raise ValueError(f"{what}: cannot read the xsubset")
    sub, sup = m.group(1).upper(), m.group(2).upper()
    for s in (sub, sup):
        if s not in known:
            raise ValueError(f"{what}: unknown set {s}")
    if set(known[sub]) - set(known[sup]):
        raise ValueError(f"{what}: {sub} is not a subset of {sup}")


@dataclass(frozen=True)
class CmfRun:
    exogenous: frozenset[Cell]  # every exogenous cell, after the swaps
    names: frozenset[str]  # the entries of the exogenous list, lower case
    swaps: tuple[tuple[tuple[Cell, ...], tuple[Cell, ...]], ...]  # (A, B)
    shocks: Shocks  # {var: {cell: value}}
    sets: dict[str, tuple[str, ...]] = field(default_factory=dict)  # xset


def _file_values(
    cmf: Path,
    name: str,
    header: str,
    ref: str,
    sets: Sets,
    domains: Mapping[str, tuple[str, ...]],
    what: str,
) -> list[float]:
    """The values of a ``shock ... = file f header "h"`` line, one per cell of
    ``ref`` in cell order: the header must have the shape of those cells."""
    from equilibria.babel.har.reader import read_har

    file = _shock_file(cmf, name)
    found = read_har(file, select_headers=[header.upper()])
    if header.upper() not in found:
        raise ValueError(f"{what}: no header {header!r} in {file}")
    arr = np.asarray(found[header.upper()].array, dtype=float)
    m = _REF.match(ref.strip())
    var, args = m.group(1).lower(), m.group(2)  # ty: ignore[missing-union-attribute]
    arglist = [a for a in (args or "").split(",") if a.strip()]
    if arglist:
        shape = tuple(
            len(sets[a.strip().strip('"').upper()])
            if a.strip().strip('"').upper() in sets
            else 1
            for a in arglist
        )
    else:
        shape = tuple(len(sets[d]) for d in domains[var])
    if arr.shape != shape:
        raise ValueError(
            f"{what}: header {header.upper()} is {arr.shape}, the shocked cells {shape}"
        )
    return [float(x) for x in arr.reshape(-1)]


def read_cmf(
    path: Path,
    sets: Sets,
    domains: Mapping[str, tuple[str, ...]],
    skip: Collection[str] = (),
) -> CmfRun:
    """The closure and the shocks of a GEMSIM Command file. A statement in
    ``skip`` (compared as ``cmf_statements`` writes it, lower case) is left out:
    a program's own add-on that the model has no variables for."""
    skipped = {s.lower() for s in skip}
    exogenous: set[Cell] = set()
    names: set[str] = set()
    swaps: list[tuple[tuple[Cell, ...], tuple[Cell, ...]]] = []
    shocks: Shocks = {}
    known = {k.upper(): tuple(v) for k, v in sets.items()}
    given = set(known)
    for st in cmf_statements(Path(path).read_text(errors="replace")):
        low = st.lower()
        if low in skipped:
            continue
        what = f"{path}: {st[:80]!r}"
        if low.startswith("xset "):
            _xset(st, known, what)
        elif low.startswith("xsubset "):
            _xsubset(st, known, what)
        elif low.startswith("exogenous "):
            for ref in _entries(st[len("exogenous ") :]):
                names.add(ref.replace(" ", "").lower())
                exogenous.update(_ref_cells(ref, known, domains, what))
        elif low.startswith("swap "):
            left, right = st[5:].split("=")
            new_exo = _ref_cells(left, known, domains, what)
            new_endo = _ref_cells(right, known, domains, what)
            if len(new_exo) != len(new_endo):
                raise ValueError(f"{what}: {len(new_exo)} cells for {len(new_endo)}")
            # GEMPACK takes either order: one side exogenous, the other not
            if new_exo and all(c in exogenous for c in new_exo):
                new_exo, new_endo = new_endo, new_exo
            clash = [c for c in new_exo if c in exogenous]
            if clash:
                raise ValueError(f"{what}: {clash[0]}: both sides exogenous")
            stray = [c for c in new_endo if c not in exogenous]
            if stray:
                raise ValueError(f"{what}: {stray[0]} is not exogenous")
            exogenous.difference_update(new_endo)
            exogenous.update(new_exo)
            swaps.append((tuple(new_exo), tuple(new_endo)))
        elif low.startswith("shock "):
            mf = _SHOCK_FILE.match(st)
            m = _SHOCK.match(st) if mf is None else None
            if mf is None and m is None:
                raise ValueError(f"{what}: cannot read the shock")
            var, args = (mf or m).groups()[:2]  # ty: ignore[missing-union-attribute]
            ref = f"{var}({args})" if args else var
            targets = _ref_cells(ref, known, domains, what)
            if mf is not None:
                values = _file_values(Path(path), mf.group(3), mf.group(4), ref,
                                      known, domains, what)  # fmt: skip
            else:
                uniform, value = m.groups()[2:]  # ty: ignore[missing-union-attribute]
                if len(targets) > 1 and not uniform:
                    raise ValueError(
                        f"{what}: one value for {len(targets)} cells needs `uniform`"
                    )
                values = [float(value)] * len(targets)
            for cell, v in zip(targets, values, strict=True):
                if cell not in exogenous:
                    raise ValueError(f"{what}: {cell} is endogenous")
                if cell[1] in shocks.get(cell[0], {}):
                    raise ValueError(f"{what}: {cell} is shocked twice")
                shocks.setdefault(cell[0], {})[cell[1]] = v
    return CmfRun(
        exogenous=frozenset(exogenous),
        names=frozenset(names),
        swaps=tuple(swaps),
        shocks=shocks,
        sets={k: v for k, v in known.items() if k not in given},
    )
