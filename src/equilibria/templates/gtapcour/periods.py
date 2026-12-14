"""GTAPCOUR in consecutive periods (MAR-290 part 4): a shock run on the data
another shock left, as RunGTAP does when a run reads another run's updated data.

GEMPACK ends a run by writing its updated database: gtap6's value headers and
GTAPCOUR's ``CVR`` and ``SCAL``, which ``gtapcour.tab`` updates with the
oligopoly's solution. The next period reads that database as its base and is
calibrated on it again. Ours does the same: ``next_database`` writes the
database at the end of a run (gtap6's ``updated.write_updated_database`` plus
the levels of ``CV`` and ``SCALE``), and ``chain_run`` runs a second shock on
it. Measured on gtapcour_10x10, FTA then productivity, in enfenr and nefenr
(measured 2026-12-13): our period-1 database is within 3.1e-6 relative of
gtapcour.exe's, and period 2 within the parity tolerance in every cell.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from equilibria.templates.gtap6.data import resolve_source
from equilibria.templates.gtap6.reports import Result
from equilibria.templates.gtap6.updated import VALUE_HEADERS, write_updated_database
from equilibria.templates.gtapcour.cmf import GtapcourRun, read_cmf_run
from equilibria.templates.gtapcour.data import BUNDLED, BUNDLED_DIR, load_gtapcour
from equilibria.templates.gtapcour.parity import (
    COURNOT_VALUES,
    NODES,
    hermite_run,
)

Values = dict[str, tuple[np.ndarray, np.ndarray]]


def end_values(values: Values, ends: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The database at the end of a run, from what ``hermite_run`` and
    ``richardson_run`` return: each value header ``V_0 exp(g/100)`` (``g`` is
    ``100 ln(V_K/V_0)``, 0 where ``V_0`` is 0), ``CVR`` and ``SCAL`` as given."""
    out = {h: np.asarray(values[h][0], dtype=float)
              * np.exp(np.asarray(values[h][1], dtype=float) / 100.0)
           for h in VALUE_HEADERS}  # fmt: skip
    out.update({h: np.asarray(ends[h], dtype=float) for h in COURNOT_VALUES})
    return out


def source_folder(source: str | Path) -> Path:
    """The folder of a dataset name or a folder, as ``load_gtapcour`` resolves it."""
    return resolve_source(
        source, bundled=BUNDLED, bundled_dir=BUNDLED_DIR, model="GTAPCOUR"
    ).resolve()


def next_database(
    source: str | Path, values: Values, ends: Mapping[str, np.ndarray], folder: Path
) -> Path:
    """Write to ``folder`` the database a run on ``source`` left, for the next
    period: ``source``'s files with its value headers, ``CVR`` and ``SCAL``
    at the end of the run."""
    return write_updated_database(
        source_folder(source), end_values(values, ends), folder
    )


def chain_run(
    source: str | Path,
    first: str | tuple[str, GtapcourRun],
    second: Path,
    folder: Path,
    nodes: int = NODES,
    solver: Callable[[], Any] | None = None,
) -> tuple[Result, Values, dict[str, np.ndarray], Path]:
    """Two consecutive periods on the family backend: ``first`` (a recorded
    experiment of ``source``, or a name and its run for a folder) from
    ``source``, then the Command file ``second`` on the database it left,
    written to ``folder``. Returns period 2 as ``hermite_run`` does, and
    ``folder``."""
    name, run = (first, None) if isinstance(first, str) else first
    _, values, ends = hermite_run(source, name, nodes=nodes, solver=solver, run=run)
    next_database(source, values, ends, folder)
    run2 = read_cmf_run(second, load_gtapcour(folder))
    ours, values2, ends2 = hermite_run(folder, second.stem, nodes=nodes,
                                       solver=solver, run=run2)  # fmt: skip
    return ours, values2, ends2, folder
