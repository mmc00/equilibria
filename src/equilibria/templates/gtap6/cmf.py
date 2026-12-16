"""GTAP 6.2's GEMSIM command files: the closure and the shock of a run.

Every recorded run (``data/gtap6/<dataset>/gemsim_<experiment>/run.cmf``) has
the standard closure of ``init.cmf`` (``EXOGENOUS``: 36 whole variables and
``qo(ENDW_COMM,REG)``); ``std`` has no swap, ``unemp`` has exactly
``swap pfactreal("UnSkLab","EU_28") = qo("UnSkLab","EU_28")``. Anything else
is an error: the template knows those two closures only. The reader is the
shared ``equilibria.babel.gempack.cmf``; domains come from ``gtap.tab``.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Literal

from equilibria.babel.gempack.cmf import (
    Cell,
    Shocks,
    cmf_statements,
    read_cmf,
    tablo_domains,
)
from equilibria.sources import iter_sources, reference
from equilibria.templates.gtap6.data import Gtap6Data, load_gtap6, tablo

EXOGENOUS: frozenset[str] = frozenset(
    {
        "afall", "afcom", "afeall", "afecom", "afereg", "afesec", "afreg",
        "afsec", "ams", "aoall", "aoreg", "aosec", "atd", "atf", "atm", "ats",
        "au", "avareg", "avasec", "cgdslack", "dpgov", "dppriv", "dpsave",
        "endwslack", "incomeslack", "pfactwld", "pop", "profitslack",
        "psaveslack", "qo(endw_comm,reg)", "tm", "tms", "to", "tp",
        "tradslack", "tx", "txs",
    }
)  # fmt: skip
UNEMP_SWAP: tuple[Cell, Cell] = (
    ("pfactreal", ("UnSkLab", "EU_28")),
    ("qo", ("UnSkLab", "EU_28")),
)
# RunGTAP 3.75's GTAP 6.2 program (CORRSENS\\gtap.exe) carries a sensitivity
# add-on; these two statements, right before the shock, switch it off (MAR-326)
CORRSENS_LINES: tuple[str, str] = (
    "exogenous delunitysens;",
    "endogenous COV_ESUBD2 COV_AOALL2 COVERR_A;",
)
_CORRSENS_SKIP = tuple(cmf_statements("\n".join(CORRSENS_LINES)))

Closure = Literal["std", "unemp"]
CLOSURES: tuple[Closure, ...] = ("std", "unemp")


@dataclass(frozen=True)
class Gtap6Run:
    closure: Closure
    shocks: Shocks  # {GEMPACK variable: {cell: value}}
    exogenous: frozenset[Cell]  # after the swaps


def domains() -> dict[str, tuple[str, ...]]:
    return tablo_domains(tablo())


def expected_cells(closure: Closure, data: Gtap6Data) -> frozenset[Cell]:
    """The exogenous cells of ``closure`` on ``data``, from its definition:
    ``EXOGENOUS`` over the TABLO domains, and for ``unemp`` the ``UNEMP_SWAP``.
    A base with no recorded runs gets the closure every recorded run uses."""
    if closure not in CLOSURES:
        raise ValueError(f"gtap6: no closure {closure!r}; known {CLOSURES}")
    sets, dom = data.sets(), domains()
    cells: set[Cell] = set()
    for v in EXOGENOUS - {"qo(endw_comm,reg)"}:
        cells.update((v, idx) for idx in product(*(sets[s] for s in dom[v])))
    cells.update(("qo", (e, r)) for e in sets["ENDW_COMM"] for r in sets["REG"])
    if closure == "unemp":
        (wage, cell), (qo, _) = UNEMP_SWAP
        endw, reg = cell
        if endw not in sets["ENDW_COMM"] or reg not in sets["REG"]:
            raise ValueError(
                f"gtap6: the unemp closure fixes the real wage of {endw} in {reg}; "
                f"{data.dataset} has endowments {sets['ENDW_COMM']} and regions "
                f"{sets['REG']}"
            )
        cells.discard((qo, cell))
        cells.add((wage, cell))
    return frozenset(cells)


def read_run(path: Path, data: Gtap6Data) -> Gtap6Run:
    run = read_cmf(path, data.sets(), domains(), skip=_CORRSENS_SKIP)
    if run.names != EXOGENOUS:
        extra, missing = run.names - EXOGENOUS, EXOGENOUS - run.names
        raise ValueError(
            f"{path}: not the std exogenous list (extra {sorted(extra)}, "
            f"missing {sorted(missing)})"
        )
    if not run.swaps:
        closure: Closure = "std"
    elif run.swaps == (((UNEMP_SWAP[0],), (UNEMP_SWAP[1],)),):
        closure = "unemp"
    else:
        raise ValueError(f"{path}: swaps {run.swaps} are not the unemp closure's")
    return Gtap6Run(closure=closure, shocks=run.shocks, exogenous=run.exogenous)


def experiments(dataset: str) -> list[str]:
    """The experiments recorded with GEMSIM for ``dataset``, sorted (an
    experiment recorded at two step paths is listed once)."""
    return sorted(
        {
            str(r.variant["experiment"])
            for r in iter_sources()
            if r.kind == "result" and r.dataset == dataset and r.tool == "gemsim"
        }
    )


# The GEMSIM step path the parity reference uses where more than one is
# recorded (maintainer, 2026-12-03). Gragg 2-4-6 is not accurate enough for the
# gtap6_20x41 tariff runs' smallest cells: qxw(MeatProd,CHN) is 0.003073 at
# 2-4-6, 0.006071 at 8-16-24 and 0.006072 at 20-40-60 in tariff_unemp (ours
# 0.006072), and 0.000264 at 2-4-6 against 0.003254 at 20-40-60 in tariff_std
# (ours 0.003254); the 27 tariff_unemp cells past 1e-4 against 2-4-6 (up to
# 2.2e-3 points) are within 3.9e-7 of 20-40-60. Ours is step-stable (Richardson
# K = 2/4 and K = 4/8 give the same values).
REFERENCE_STEPS: dict[tuple[str, str], str] = {
    ("gtap6_20x41", "tariff_unemp"): "20-40-60",
    ("gtap6_20x41", "tariff_std"): "20-40-60",
}


def gemsim_run(dataset: str, experiment: str) -> Path:
    """The folder of the GEMSIM run the parity compares against."""
    steps = REFERENCE_STEPS.get((dataset, experiment))
    if steps is None:
        return reference(dataset, "gemsim", experiment=experiment)
    return reference(dataset, "gemsim", experiment=experiment, steps=steps)


def run_cmf(dataset: str, experiment: str) -> Path:
    return gemsim_run(dataset, experiment) / "run.cmf"


def load_run(dataset: str, experiment: str) -> Gtap6Run:
    return read_run(run_cmf(dataset, experiment), load_gtap6(dataset))


def closure_cells(dataset: str, closure: Closure) -> frozenset[Cell]:
    """The exogenous cells of ``closure`` on ``dataset``: every recorded run
    of that closure must give the same cells."""
    found = {
        run.exogenous
        for run in (load_run(dataset, e) for e in experiments(dataset))
        if run.closure == closure
    }
    if len(found) != 1:
        raise ValueError(f"{dataset}: {len(found)} different {closure} closures")
    return found.pop()
