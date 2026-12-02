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
from pathlib import Path
from typing import Literal

from equilibria.babel.gempack.cmf import Cell, Shocks, read_cmf, tablo_domains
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
Closure = Literal["std", "unemp"]


@dataclass(frozen=True)
class Gtap6Run:
    closure: Closure
    shocks: Shocks  # {GEMPACK variable: {cell: value}}
    exogenous: frozenset[Cell]  # after the swaps


def domains() -> dict[str, tuple[str, ...]]:
    return tablo_domains(tablo())


def read_run(path: Path, data: Gtap6Data) -> Gtap6Run:
    run = read_cmf(path, data.sets(), domains())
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
    """The experiments recorded with GEMSIM for ``dataset``, sorted."""
    return sorted(
        str(r.variant["experiment"])
        for r in iter_sources()
        if r.kind == "result" and r.dataset == dataset and r.tool == "gemsim"
    )


def run_cmf(dataset: str, experiment: str) -> Path:
    return reference(dataset, "gemsim", experiment=experiment) / "run.cmf"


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
