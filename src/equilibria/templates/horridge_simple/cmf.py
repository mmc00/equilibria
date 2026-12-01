"""SIMPLE's GEMSIM command files: the closure and the shocks of a run.

Every recorded run (``data/<dataset>/gemsim_<experiment>/run.cmf``) uses the
TABMate closure of ``fixcap.cmf`` / ``mobcap.cmf``: the exogenous list
``afac ffac fqexp ftot pfimp phi xfac_i``, and for fixcap the two ``swap``
lines (``xfac("capital",IND) = ffac("capital",IND)`` and ``ffac_i("capital")
= xfac_i("capital")``). Anything else is an error: the template knows those
two closures only.

A shock line is ``shock <var>[(<arg>, ...)] = [uniform] <pct>;``. An argument is
an element (case-insensitive, as GEMPACK: ``"srv"``, ``Srv``) or a set name
(every element); no arguments means every cell. Values are GEMPACK
percentages (ADR-0003).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from equilibria.sources import iter_sources
from equilibria.templates.horridge_simple.data import SimpleData

EXOGENOUS: frozenset[str] = frozenset(
    {"afac", "ffac", "fqexp", "ftot", "pfimp", "phi", "xfac_i"}
)
FIXCAP_SWAPS: frozenset[tuple[str, str]] = frozenset(
    {('xfac("capital",ind)', 'ffac("capital",ind)'),
     ('ffac_i("capital")', 'xfac_i("capital")')}
)  # fmt: skip
SHOCKABLE: dict[str, tuple[str, ...]] = {
    "afac": ("FAC", "IND"),
    "pfimp": ("COM",),
    "fqexp": ("COM",),
    "ftot": ("LOCFIN",),
}

Shocks = dict[str, dict[tuple[str, ...], float]]


@dataclass(frozen=True)
class CmfRun:
    closure: str  # "fixcap" or "mobcap"
    shocks: Shocks  # {var: {cell: GEMPACK %}}
    exogenous_cells: frozenset[tuple[str, ...]] = frozenset()
    # (var_upper, indices) for each exogenous cell after swaps


def _statements(text: str) -> list[str]:
    """The cmf's statements: comments (``! ...`` to end of line) removed, split
    at ``;``, whitespace collapsed."""
    lines = [ln.split("!", 1)[0] for ln in text.splitlines()]
    return [" ".join(s.split()) for s in " ".join(lines).split(";") if s.strip()]


def _sets(data: SimpleData) -> dict[str, tuple[str, ...]]:
    return {
        "FAC": data.facs,
        "IND": data.inds,
        "COM": data.coms,
        "LOCFIN": data.locfin,
    }


def _cells(var: str, args: list[str], data: SimpleData) -> list[tuple[str, ...]]:
    sets = _sets(data)
    domain = SHOCKABLE[var]
    if not args:
        return list(product(*(sets[s] for s in domain)))
    if len(args) != len(domain):
        raise ValueError(f"shock on {var}: {len(args)} arguments for {domain}")
    choices = []
    for arg, dom in zip(args, domain, strict=True):
        arg = arg.strip().strip('"')
        if arg.upper() in sets and arg.upper() != dom:
            raise ValueError(f"shock on {var}: set {arg} is not {dom}")
        if arg.upper() == dom:
            choices.append(sets[dom])
            continue
        match = [e for e in sets[dom] if e.lower() == arg.lower()]
        if not match:
            raise ValueError(f"shock on {var}: no element {arg!r} in {dom}")
        choices.append((match[0],))
    return list(product(*choices))


_SHOCK = re.compile(
    r"^shock\s+(\w+)\s*(?:\((.*)\))?\s*=\s*(uniform\s+)?([-+]?[\d.eE+-]+)$", re.I
)


def _exogenous_cells_after_swaps(
    exogenous_vars: set[str], swaps: set[tuple[str, str]], data: SimpleData
) -> frozenset[tuple[str, ...]]:
    """Compute exogenous cells after applying swaps.

    Start with all cells of exogenous_vars, then for each swap, remove the LHS
    variable's cells and add the RHS variable's cells (or just the specified
    indices if the swap is cell-level).

    For SIMPLE, swaps are cell-level: 'xfac("capital",ind)' means only
    xfac(capital, *) are affected.
    """
    cells: set[tuple[str, ...]] = set()

    # Map variable names to their domains
    domains = {
        "afac": ("FAC", "IND"),
        "ffac": ("FAC", "IND"),
        "xfac": ("FAC", "IND"),
        "xfac_i": ("FAC",),
        "ffac_i": ("FAC",),
        "pfimp": ("COM",),
        "fqexp": ("COM",),
        "ftot": ("LOCFIN",),
        "phi": (),
    }

    # Start: all cells of exogenous variables
    for var in exogenous_vars:
        var_upper = var.upper()
        if var in domains:
            domain = domains[var]
            if domain == ():
                cells.add((var_upper,))
            elif domain == ("FAC",):
                for f in data.facs:
                    cells.add((var_upper, f))
            elif domain == ("IND",):
                for i in data.inds:
                    cells.add((var_upper, i))
            elif domain == ("COM",):
                for c in data.coms:
                    cells.add((var_upper, c))
            elif domain == ("LOCFIN",):
                for u in data.locfin:
                    cells.add((var_upper, u))
            elif domain == ("FAC", "IND"):
                for f in data.facs:
                    for i in data.inds:
                        cells.add((var_upper, f, i))

    # Apply swaps: for fixcap, remove LHS and add RHS (cell-level)
    if swaps:
        # Fixcap swaps are:
        # 'xfac("capital",ind)' ↔ 'ffac("capital",ind)' - affects xfac and ffac for capital
        # 'ffac_i("capital")' ↔ 'xfac_i("capital")' - affects ffac_i and xfac_i for capital
        for lhs_str, rhs_str in swaps:
            # For xfac/ffac: remove (XFAC, capital, i) and (FFAC, capital, i), add (FFAC, capital, i) and (XFAC, capital, i)
            if "xfac" in lhs_str.lower():
                for i in data.inds:
                    cells.discard(("XFAC", "Capital", i))
                    cells.add(("FFAC", "Capital", i))
            elif "ffac_i" in lhs_str.lower():
                cells.discard(("FFAC_I", "Capital"))
                cells.add(("XFAC_I", "Capital"))

    return frozenset(cells)


def read_cmf(path: Path, data: SimpleData) -> CmfRun:
    exogenous: set[str] = set()
    swaps: set[tuple[str, str]] = set()
    shocks: Shocks = {}
    for st in _statements(Path(path).read_text()):
        low = st.lower()
        if low.startswith("exogenous "):
            exogenous.update(low.split()[1:])
        elif low.startswith("swap "):
            left, right = low[5:].replace(" ", "").split("=")
            swaps.add((left, right))
        elif low.startswith("shock "):
            m = _SHOCK.match(st)
            if m is None:
                raise ValueError(f"{path}: cannot read {st!r}")
            var, args, _, value = m.groups()
            var = var.lower()
            if var not in SHOCKABLE:
                raise ValueError(f"{path}: shock on {var}, not an instrument")
            arglist = [a for a in (args or "").split(",") if a.strip()]
            cells = shocks.setdefault(var, {})
            for cell in _cells(var, arglist, data):
                cells[cell] = float(value)
    if (
        exogenous != EXOGENOUS
        or not (swaps <= FIXCAP_SWAPS)
        or (swaps and swaps != FIXCAP_SWAPS)
    ):
        raise ValueError(
            f"{path}: closure not fixcap or mobcap (exogenous {sorted(exogenous)}, "
            f"swaps {sorted(swaps)})"
        )

    # Compute exogenous cells after applying swaps
    exogenous_cells = _exogenous_cells_after_swaps(exogenous, swaps, data)

    return CmfRun(
        closure="fixcap" if swaps else "mobcap",
        shocks=shocks,
        exogenous_cells=exogenous_cells,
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
