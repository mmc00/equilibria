"""SIMPLE's GEMSIM command files: the closure and the shocks of a run.

A closure is a list of exogenous cells. GEMSIM builds it from the cmf in order:
every cell of each ``exogenous <var>`` line, then each ``swap A = B`` makes the
cells of ``A`` exogenous and the cells of ``B`` endogenous (``A`` must be
endogenous and ``B`` exogenous, cell for cell). A variable's cells are read from
its declaration in the dataset's ``simple.tab`` (``(all,f,FAC)(all,i,IND)
xfac(f,i)``), so no domain is typed here.

Every recorded run (``data/<dataset>/gemsim_<experiment>/run.cmf``) starts from
the TABMate closure ``afac ffac fqexp ftot pfimp phi xfac_i``; with no swap it is
``mobcap``, with swaps ``fixcap``. Another exogenous list is an error: the
template knows those two closures only.

A shock line is ``shock <var>[(<arg>, ...)] = [uniform] <pct>;``. An argument is
an element (case-insensitive, as GEMPACK: ``"srv"``, ``Srv``) or a set name
(every element); no arguments means every cell. Values are GEMPACK
percentages (ADR-0003). As in GEMSIM, a shock on an endogenous cell, a cell
shocked twice, and one value for several cells without ``uniform`` are errors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path
from typing import Literal

from equilibria.sources import iter_sources
from equilibria.templates.horridge_simple.data import (
    EXPORTS,
    SOURCES,
    SimpleData,
    model_folder,
)

# the TABMate closure every recorded run starts from
EXOGENOUS: frozenset[str] = frozenset(
    {"afac", "ffac", "fqexp", "ftot", "pfimp", "phi", "xfac_i"}
)

Cell = tuple[str, tuple[str, ...]]  # (GEMPACK variable, lower case; index)
Shocks = dict[str, dict[tuple[str, ...], float]]


@dataclass(frozen=True)
class CmfRun:
    closure: Literal["fixcap", "mobcap"]  # swaps, or none
    shocks: Shocks  # {var: {cell: GEMPACK %}}
    exogenous: frozenset[Cell]  # every exogenous cell, after the swaps


def _statements(text: str) -> list[str]:
    """The statements of a cmf or TABLO file: comments (``! ...`` to end of
    line in a cmf, ``! ... !`` in TABLO, both cut at the first ``!`` of a
    line) removed, split at ``;``, whitespace collapsed."""
    lines = [ln.split("!", 1)[0] for ln in text.splitlines()]
    return [" ".join(s.split()) for s in " ".join(lines).split(";") if s.strip()]


_DECL = re.compile(r"^((?:\(all,\w+,\w+\))*)\s*(\w+)\s*(?:\(([\w,]*)\))?$", re.I)
_ALL = re.compile(r"\(all,\w+,(\w+)\)", re.I)
_KEYWORDS = ("variable", "equation", "update", "coefficient", "formula", "read",
             "set", "subset", "file", "backsolve", "assertion", "zerodivide")  # fmt: skip


@cache
def tablo_domains(tab: Path) -> dict[str, tuple[str, ...]]:
    """``{variable (lower case): its sets}`` from the ``Variable`` statements
    of a TABLO file. A statement after ``Variable`` keeps declaring variables
    until another keyword starts one."""
    out: dict[str, tuple[str, ...]] = {}
    in_variables = False
    for st in _statements(Path(tab).read_text()):
        st = re.sub(r"#.*?#", "", st).strip()  # labels
        word = re.match(r"[a-z]*", st.lower())
        word = word.group(0) if word else ""
        if word in _KEYWORDS:
            in_variables = word == "variable"
            if not in_variables:
                continue
            st = st[len("variable") :].strip()
        if not in_variables:
            continue
        st = re.sub(
            r"^\((?:change|levels|linear|percent_change)\)\s*", "", st, flags=re.I
        )
        m = _DECL.match(st.replace(" ", ""))
        if m is None:
            raise ValueError(f"{tab}: cannot read the variable statement {st!r}")
        alls, name, _ = m.groups()
        out[name.lower()] = tuple(s.upper() for s in _ALL.findall(alls))
    return out


def tablo_sets(data: SimpleData) -> dict[str, tuple[str, ...]]:
    """The elements of every set ``simple.tab`` declares."""
    fin = (*data.locfin, EXPORTS)
    return {
        "COM": data.coms,
        "IND": data.inds,
        "SEC": tuple(c for c in data.coms if c in set(data.inds)),
        "FIN": fin,
        "LOCFIN": data.locfin,
        "USR": (*data.inds, *fin),
        "LOCUSR": data.locusr,
        "SRC": SOURCES,
        "FAC": data.facs,
    }


def _domains(data: SimpleData) -> dict[str, tuple[str, ...]]:
    return tablo_domains(model_folder(data.dataset) / "simple.tab")


def cells(
    var: str, args: list[str], data: SimpleData, what: str = "cmf"
) -> list[tuple[str, ...]]:
    """The cells ``var(args)`` names: an element (any case), a set name (every
    element) or, with no arguments, every cell of the variable."""
    domains = _domains(data)
    if var not in domains:
        raise ValueError(f"{what}: {var} is not a variable of simple.tab")
    sets = tablo_sets(data)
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
    r"^shock\s+(\w+)\s*(?:\((.*)\))?\s*=\s*(uniform\s+)?([-+]?[\d.eE+-]+)$", re.I
)


def _ref_cells(ref: str, data: SimpleData, what: str) -> list[Cell]:
    m = _REF.match(ref.strip())
    if m is None:
        raise ValueError(f"{what}: cannot read {ref!r}")
    var, args = m.group(1).lower(), m.group(2)
    arglist = [a for a in (args or "").split(",") if a.strip()]
    return [(var, c) for c in cells(var, arglist, data, what)]


def read_cmf(path: Path, data: SimpleData) -> CmfRun:
    exogenous: set[Cell] = set()
    names: set[str] = set()
    swapped = False
    shocks: Shocks = {}
    for st in _statements(Path(path).read_text()):
        low = st.lower()
        what = f"{path}: {st!r}"
        if low.startswith("exogenous "):
            for var in st.split()[1:]:
                names.add(var.lower())
                exogenous.update(_ref_cells(var, data, what))
        elif low.startswith("swap "):
            left, right = st[5:].split("=")
            new_exo = _ref_cells(left, data, what)
            new_endo = _ref_cells(right, data, what)
            if len(new_exo) != len(new_endo):
                raise ValueError(f"{what}: {len(new_exo)} cells for {len(new_endo)}")
            clash = [c for c in new_exo if c in exogenous]
            if clash:
                raise ValueError(f"{what}: {clash[0]} is already exogenous")
            stray = [c for c in new_endo if c not in exogenous]
            if stray:
                raise ValueError(f"{what}: {stray[0]} is not exogenous")
            exogenous.difference_update(new_endo)
            exogenous.update(new_exo)
            swapped = True
        elif low.startswith("shock "):
            m = _SHOCK.match(st)
            if m is None:
                raise ValueError(f"{what}: cannot read the shock")
            var, args, uniform, value = m.groups()
            ref = f"{var}({args})" if args else var
            targets = _ref_cells(ref, data, what)
            if len(targets) > 1 and not uniform:
                raise ValueError(
                    f"{what}: one value for {len(targets)} cells needs `uniform`"
                )
            for cell in targets:
                if cell not in exogenous:
                    raise ValueError(f"{what}: {cell} is endogenous")
                if cell[1] in shocks.get(cell[0], {}):
                    raise ValueError(f"{what}: {cell} is shocked twice")
                shocks.setdefault(cell[0], {})[cell[1]] = float(value)
    if names != EXOGENOUS:
        raise ValueError(
            f"{path}: closure not fixcap or mobcap (exogenous {sorted(names)})"
        )
    return CmfRun(
        closure="fixcap" if swapped else "mobcap",
        shocks=shocks,
        exogenous=frozenset(exogenous),
    )


def experiments(dataset: str) -> list[str]:
    """The experiments recorded with GEMSIM for ``dataset``, sorted."""
    return sorted(
        str(r.variant["experiment"])
        for r in iter_sources()
        if r.kind == "result" and r.dataset == dataset and r.tool == "gemsim"
    )


def run_cmf(dataset: str, experiment: str) -> Path:
    """The ``run.cmf`` of a recorded run."""
    from equilibria.sources import reference

    return reference(dataset, "gemsim", experiment=experiment) / "run.cmf"


def closure_cells(dataset: str, closure: str) -> frozenset[Cell]:
    """The exogenous cells of ``closure`` on ``dataset``: every recorded run of
    that closure must give the same cells."""
    from equilibria.templates.horridge_simple.data import load_simple

    data = load_simple(dataset)
    found = {
        run.exogenous
        for run in (read_cmf(run_cmf(dataset, e), data) for e in experiments(dataset))
        if run.closure == closure
    }
    if len(found) != 1:
        raise ValueError(f"{dataset}: {len(found)} different {closure} closures")
    return found.pop()
