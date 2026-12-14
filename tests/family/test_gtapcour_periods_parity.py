"""GTAPCOUR in consecutive periods on gtapcour_10x10 against RunGTAP's
gtapcour.exe (MAR-290 part 4), cell by cell, on the family backend (JAX).

Period 1 is the FTA run; period 2 is the productivity shock on the database
period 1 left (data/gtapcour_periods/tools/record_vm.py records gtapcour.exe's
chain on its own ``updated.har``). Ours runs period 1, writes its own database
(``periods.next_database``) and runs period 2 on it (``periods.chain_run``).

- ``test_period1_database_matches_gempack``: our period-1 database against
  gtapcour.exe's ``updated.har``, every header within ``TOL_VALUES``.
- ``test_chain_matches_gempack``: period 2 at the parity tolerance of
  gtapcour_28x3, no cell exception.

PR CI runs enfenr; nefenr is ``slow`` (each chain about 0.3 minutes on the Mac).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("jax")

from equilibria.babel.har.reader import read_har  # noqa: E402
from equilibria.sources import reference  # noqa: E402
from equilibria.templates.gtap6.updated import VALUE_HEADERS  # noqa: E402
from equilibria.templates.gtapcour.data import load_gtapcour  # noqa: E402
from equilibria.templates.gtapcour.parity import (  # noqa: E402
    COURNOT_VALUES,
    TOL_VALUES,
    compare_run,
    hermite_run,
)
from equilibria.templates.gtapcour.periods import chain_run, end_values  # noqa: E402

DS = "gtapcour_10x10"
CLOSURES = [pytest.param("enfenr"), pytest.param("nefenr", marks=pytest.mark.slow)]


def _record(experiment: str) -> Path:
    return reference(DS, "gempack", experiment=experiment, steps="20-40-60")


@pytest.mark.needs_mumps
def test_period1_database_matches_gempack() -> None:
    _, values, ends = hermite_run(DS, "ftenfenr")
    ours = end_values(values, ends)
    theirs = read_har(_record("ftenfenr") / "updated.har")
    worst = 0.0
    for h in (*VALUE_HEADERS, *COURNOT_VALUES):
        r = np.asarray(theirs[h].array, dtype=float)
        o = np.asarray(ours[h], dtype=float).reshape(r.shape)
        nz = r != 0
        assert not np.any(o[~nz]), f"{h}: ours moved a zero cell"
        worst = max(worst, float(np.max(np.abs(o[nz] / r[nz] - 1.0), initial=0.0)))
    assert worst <= TOL_VALUES, f"worst {worst:.3e}"


@pytest.mark.needs_mumps
@pytest.mark.parametrize("closure", CLOSURES)
def test_chain_matches_gempack(closure: str, tmp_path: Path) -> None:
    second = _record(f"ft{closure}_prod")
    ours, values, ends, folder = chain_run(
        DS, f"ft{closure}", second / "run.cmf", tmp_path / "period1"
    )
    gaps = compare_run(ours, load_gtapcour(folder), folder, f"ft{closure}_prod",
                       values, ends, exceptions={}, reference=second)  # fmt: skip
    assert sum(v.compared for v in gaps.by_var.values()) > 30000
    assert set(gaps.values) == {*VALUE_HEADERS, *COURNOT_VALUES}
    over = gaps.over_tolerance()
    assert not over, "\n".join(over)
