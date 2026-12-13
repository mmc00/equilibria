"""GTAPCOUR's GEMSIM command files: the closure and the shock of a run.

Every recorded run (``data/gtapcour/<dataset>/gemsim_<experiment>/run.cmf``)
is ``Exogenous ... ; Rest Endogenous;`` with no swap, over sets its ``xset``
lines define. The closures differ in three switches (design, "Closures"):

- entry (``en``: ``entryslack`` fixed) or none (``ne``: ``firms`` fixed);
- full employment (``fe``: ``qo(ENDW_COMM,REG)``) or unemployment (``un``:
  the real wage ``pfactreal`` of unskilled labour in Morocco fixed, its
  employment free);
- no tax replacement (``nr``: ``tp`` fixed) or tax replacement (``tr``:
  ``del_ttaxr`` fixed, ``tp`` free).

Six are recorded: enfenr, enfetr, enuntr, nefenr, nefetr, neuntr. Anything
else is an error. The reader is the shared ``equilibria.babel.gempack.cmf``;
domains come from ``gtapcour.tab``.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Literal

from equilibria.babel.gempack.cmf import Cell, Shocks, read_cmf, tablo_domains
from equilibria.sources import SourceRecord, iter_sources, reference
from equilibria.templates.gtapcour.data import BUNDLED_DIR, GtapcourData, load_gtapcour

Closure = Literal["enfenr", "enfetr", "enuntr", "nefenr", "nefetr", "neuntr"]
CLOSURES: tuple[Closure, ...] = ("enfenr", "enfetr", "enuntr", "nefenr", "nefetr",
                                 "neuntr")  # fmt: skip

# every run: these whole variables
WHOLE: tuple[str, ...] = (
    "pop", "psaveslack", "pfactwld", "profitslack", "incomeslack", "endwslack",
    "cgdslack", "tradslack", "ams", "atm", "atf", "ats", "atd", "aosec", "aoreg",
    "avasec", "avareg", "afcom", "afsec", "afreg", "afecom", "afesec", "afereg",
    "afall", "afeall", "au", "dppriv", "dpgov", "dpsave", "to", "tm", "tms", "tx",
    "txs",
)  # fmt: skip
# the region and endowment of the unemployment closures
UNEMP_REGION, UNEMP_ENDOWMENT = "MOR", "UnSkLab"


@dataclass(frozen=True)
class GtapcourRun:
    closure: Closure | None  # None: a Command-file closure, none of the six
    shocks: Shocks  # {GEMPACK variable: {cell: value}}
    exogenous: frozenset[Cell]


def model_folder() -> Path:
    """The GEMPACK model folder (``kind: model``, ``model: gtapcour``)."""
    found = [
        r.path for r in iter_sources() if r.kind == "model" and r.model == "gtapcour"
    ]
    if len(found) != 1:
        raise FileNotFoundError(f"gtapcour: expected one kind-model folder, {found}")
    return found[0]


def tablo() -> Path:
    """``gtapcour.tab``: the wheel's copy, else the repository's model folder."""
    bundled = BUNDLED_DIR / "gtapcour.tab"
    return bundled if bundled.is_file() else model_folder() / "gtapcour.tab"


def domains() -> dict[str, tuple[str, ...]]:
    return tablo_domains(tablo())


def expected_cells(closure: Closure, data: GtapcourData) -> frozenset[Cell]:
    """The exogenous cells of ``closure`` on ``data``, from the switches."""
    if closure not in CLOSURES:
        raise ValueError(f"gtapcour: no closure {closure!r}; known {CLOSURES}")
    sets, dom = data.sets(), domains()
    cells: set[Cell] = set()
    for v in WHOLE:
        cells.update((v, idx) for idx in product(*(sets[s] for s in dom[v])))
    reg, endw, olig = sets["REG"], sets["ENDW_COMM"], data.olig
    cells.update(("aoall", (j, r)) for j in data.noli_sect for r in reg)
    for v in ("oscale", "mkupslack", "entryslack" if closure[:2] == "en" else "firms"):
        cells.update((v, (i, r)) for i in olig for r in reg)
    if closure[2:4] != "fe" and (
        UNEMP_REGION not in reg or UNEMP_ENDOWMENT not in endw
    ):
        raise ValueError(
            f"gtapcour: the {closure} closure fixes the real wage of "
            f"{UNEMP_ENDOWMENT} in {UNEMP_REGION}; {data.base.dataset} has "
            f"endowments {endw} and regions {reg}"
        )
    if closure[2:4] == "fe":
        cells.update(("qo", (e, r)) for e in endw for r in reg)
    else:
        cells.update(("qo", (e, r)) for e in endw for r in reg
                     if (e, r) != (UNEMP_ENDOWMENT, UNEMP_REGION))  # fmt: skip
        cells.add(("pfactreal", (UNEMP_ENDOWMENT, UNEMP_REGION)))
    tax = "tp" if closure[4:] == "nr" else "del_ttaxr"
    cells.update((tax, (r,)) for r in reg)
    return frozenset(cells)


def closure_cells(
    closure: Closure | frozenset[Cell], data: GtapcourData
) -> frozenset[Cell]:
    """The exogenous cells of a named closure, or the cells themselves."""
    if isinstance(closure, str):
        return expected_cells(closure, data)
    return frozenset(closure)


def read_cmf_run(path: Path, data: GtapcourData) -> GtapcourRun:
    """Any Command file's closure (its swaps applied) and shocks; ``closure``
    names one of the six when the cells are one of them."""
    run = read_cmf(path, data.sets(), domains())
    named: Closure | None = None
    for c in CLOSURES:
        try:
            cells = expected_cells(c, data)
        except ValueError:  # a named closure this database cannot take
            continue
        if run.exogenous == cells:
            named = c
            break
    return GtapcourRun(closure=named, shocks=run.shocks,
                       exogenous=run.exogenous)  # fmt: skip


def read_run(path: Path, data: GtapcourData) -> GtapcourRun:
    run = read_cmf(path, data.sets(), domains())
    sets = data.sets()
    has_unemp = UNEMP_REGION in sets["REG"] and UNEMP_ENDOWMENT in sets["ENDW_COMM"]
    for closure in CLOSURES:
        if closure[2:4] == "un" and not has_unemp:
            continue  # its cell is not in this base (expected_cells raises)
        if run.exogenous == expected_cells(closure, data):
            break
    else:
        raise ValueError(f"{path}: the exogenous cells are none of the six closures")
    if run.swaps:
        raise ValueError(f"{path}: swaps {run.swaps}: the six closures have none")
    return GtapcourRun(closure=closure, shocks=run.shocks, exogenous=run.exogenous)


# The steps of a dataset's main runs when they come from RunGTAP's gtapcour.exe
# on the VM rather than GEMSIM (gtapcour_3x3 and gtapcour_7x5 have no GEMSIM
# runs: data/gtapcour_datasets/tools/record_vm.py).
VM_STEPS = "20-40-60"


def _main_tool(dataset: str) -> str:
    """``gemsim`` when ``dataset`` has GEMSIM runs, else ``gempack`` (the VM's)."""
    tools = {
        r.tool for r in iter_sources() if r.kind == "result" and r.dataset == dataset
    }
    return "gemsim" if "gemsim" in tools else "gempack"


def _period2(record: SourceRecord) -> bool:
    """True for a run solved on another run's updated data (period 2 of a chain,
    data/gtapcour_periods/tools/record_vm.py records it with a ``period1`` input)."""
    return "period1" in (record.raw.get("generated_from") or {})


def experiments(dataset: str) -> list[str]:
    """The single-shock experiments recorded for ``dataset`` with GEMSIM, or with
    gtapcour.exe at 20-40-60 when it has no GEMSIM runs, sorted; period 2 of a
    chain is not one of them."""
    tool = _main_tool(dataset)
    return sorted(
        {
            str(r.variant["experiment"])
            for r in iter_sources()
            if r.kind == "result"
            and r.dataset == dataset
            and r.tool == tool
            and (tool == "gemsim" or r.variant.get("steps") == VM_STEPS)
            and not _period2(r)
        }
    )


def gemsim_run(dataset: str, experiment: str) -> Path:
    """The folder of the main run of ``experiment`` (its ``run.cmf`` is the
    closure and the shock): GEMSIM's, or gtapcour.exe's at 20-40-60 when the
    dataset has no GEMSIM runs."""
    if _main_tool(dataset) == "gemsim":
        return reference(dataset, "gemsim", experiment=experiment)
    return reference(dataset, "gempack", experiment=experiment, steps=VM_STEPS)


# The reference a run is compared against where it is not GEMSIM's 20-40-60
# (maintainer, 2026-12-05): the FTA runs move qxs(sgp,EU,MOR) by +3714 %, where
# GEMPACK's own step error at 20-40-60 is 5.4e-3 points (RunGTAP's gtapcour.exe
# at 40-80-120 moves that cell by that much, toward the levels template), so
# they are compared against the 40-80-120 records of data/gtapcour_steps.
REFERENCE_RUNS: dict[tuple[str, str], str] = {
    ("gtapcour_28x3", e): "40-80-120"
    for e in ("ftenfenr", "ftenfetr", "ftnefenr", "ftnefetr", "ftneuntr")
}


def reference_run(dataset: str, experiment: str) -> Path:
    """The folder of the run the parity compares ``experiment`` against."""
    steps = REFERENCE_RUNS.get((dataset, experiment))
    if steps is None:
        return gemsim_run(dataset, experiment)
    return reference(dataset, "gempack", experiment=experiment, steps=steps)


def load_run(dataset: str, experiment: str) -> GtapcourRun:
    return read_run(gemsim_run(dataset, experiment) / "run.cmf", load_gtapcour(dataset))
