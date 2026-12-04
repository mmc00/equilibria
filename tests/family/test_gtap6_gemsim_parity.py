"""GTAP 6.2 on the family backend (JAX) against every recorded GEMSIM run and
against the Pyomo route, cell by cell (port-to-jax step 10; change gtap6-jax).

- ``test_family_matches_gemsim``: the K = 2 and K = 4 paths combined by
  Richardson and compared by ``parity.compare_run``, unchanged: every percent
  and Divisia cell within 1e-4 points, every updated.har value within 1e-5
  relative, VIWS against the updated identity (maintainer, 2026-12-03), the
  same counts and cell exceptions as the Pyomo parity test. The same run checks
  that the shock moves the model: from ``check`` to the last step, in our run
  and in GEMSIM's, far beyond those bounds (a no-op shock or reference cannot
  pass).
- ``test_family_matches_pyomo``: every cell of every period of both paths
  within 1e-9 of ``|JAX - Pyomo| / max(|Pyomo|, 1)`` (maintainer, 2026-12-04;
  measured worst 8.2e-11 at 16718a10, 10x7 prod, ``PFACTREAL(Land,USA)``); a
  failure names every period over the bound.

Each test makes its own runs: CI runs this suite on 4 workers and splits a long
file by test, so a run shared through a fixture would be rebuilt by every
worker and split that touches it.

gtap6_20x41 is ``slow`` (local only; measured at f588873f: 2.4 to 3.0 minutes
and 2.0 to 2.6 GB per run on JAX with MUMPS, as scipy's LU does not fit it;
all 10 runs pass) and is compared with GEMSIM only:
the Pyomo route is past its 3-minute cap there (ADR-0014).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("jax")

from equilibria.templates.gtap6.blocks import CARRY  # noqa: E402
from equilibria.templates.gtap6.cmf import experiments, load_run  # noqa: E402
from equilibria.templates.gtap6.data import load_gtap6  # noqa: E402
from equilibria.templates.gtap6.parity import (  # noqa: E402
    CELL_EXCEPTIONS,
    compare_run,
    read_reference,
    richardson_run,
)
from equilibria.templates.gtap6.template import levels_shock, run_exercise  # noqa: E402
from tests.templates.gtap6.test_gtap6_parity import (  # noqa: E402
    COUNTS,
    IDENTITY_CELLS,
)

STEPS = (2, 4)
TOL_PYOMO = 1e-9  # |JAX - Pyomo| / max(|Pyomo|, 1), maintainer 2026-12-04
# a shock moves the model: ours at least 1e-3 (scaled as TOL_PYOMO; measured
# 1.0e-2 at least, the numeraire's 1 %), GEMSIM's percent cells at least 0.1
# points (1000x the 1e-4 bound; measured 1 point at least)
MOVES_OURS = 1e-3
MOVES_GEMSIM = 0.1

SMALL = ("gtap6_3x3", "gtap6_10x7")
SLOW = [pytest.mark.slow, pytest.mark.needs_mumps]
CASES = [(ds, e) for ds in SMALL for e in experiments(ds)]
ALL_CASES = [
    *CASES,
    *(pytest.param("gtap6_20x41", e, marks=SLOW) for e in experiments("gtap6_20x41")),
]

Cells = dict[tuple[str, tuple], float]


def _cells(m: Any) -> dict[str, Cells]:
    return {
        t: {(n, i): v for n in m.var_names() for i, v in m.values(n, t).items()}
        for t in m.periods
    }


@pytest.mark.parametrize(("dataset", "experiment"), ALL_CASES)
def test_family_matches_gemsim(dataset: str, experiment: str) -> None:
    last: dict[str, Cells] = {}

    def keep(k: int, m: Any) -> None:
        if k == STEPS[-1]:
            last.update(_cells(m))

    ours, values = richardson_run(
        dataset, experiment, steps=STEPS, backend="family", keep=keep
    )
    gaps = compare_run(ours, load_gtap6(dataset), dataset, experiment, values=values)
    assert gaps.pending == []
    if dataset in COUNTS:
        compared = sum(v.compared for v in gaps.by_var.values())
        assert (compared, sum(gaps.excluded.values())) == COUNTS[dataset]
        assert gaps.identity_cells == {"VIWS": IDENTITY_CELLS[dataset]}
    expected = {
        f"{var}{cell}"
        for (ds, run, var, cell) in CELL_EXCEPTIONS
        if (ds, run) == (dataset, experiment)
    }
    assert set(gaps.exceptions) == expected
    over = gaps.over_tolerance()
    assert not over, "\n".join(over)

    # the shock moves the model, ours and GEMSIM's
    shocks = levels_shock(load_run(dataset, experiment).shocks)
    shocked = {(n, key) for n, cells in shocks.items() for key in cells}
    check, end = last["check"], last[f"step_{STEPS[-1]}"]
    moved = max(
        abs(v - check[c]) / max(abs(check[c]), 1.0)
        for c, v in end.items()
        if c not in shocked and c[0] not in CARRY
    )
    assert moved > MOVES_OURS, f"the shock moved our model by {moved:.2e}"
    pct = {n for n, (kind, _) in ours.items() if kind == "pct"}
    ref = read_reference(dataset, experiment)
    theirs = max(
        float(np.abs(x).max()) for n, (_, x) in ref.items() if n in pct and x.size
    )
    assert theirs > MOVES_GEMSIM, f"GEMSIM's largest percent change is {theirs:.2e}"


@pytest.mark.needs_mumps
@pytest.mark.needs_asl
@pytest.mark.parametrize(("dataset", "experiment"), CASES)
def test_family_matches_pyomo(dataset: str, experiment: str) -> None:
    over: list[str] = []
    for k in STEPS:
        fam = run_exercise(dataset, experiment, steps=k, backend="family")
        pyo = run_exercise(dataset, experiment, steps=k)
        for ex in (fam, pyo):
            assert {o["code"] for t, o in ex.codes.items() if t != "base"} == {
                "optimal"
            }
        ours, theirs = _cells(fam.model), _cells(pyo.model)
        assert ours.keys() == theirs.keys()
        for period, cells in theirs.items():
            assert ours[period].keys() == cells.keys(), (k, period)
            worst, where = 0.0, next(iter(cells))
            for cell, y in cells.items():
                d = abs(ours[period][cell] - y) / max(abs(y), 1.0)
                if not d <= worst:  # a NaN lands here too
                    worst, where = d, cell
            if not worst <= TOL_PYOMO:
                over.append(f"K={k} {period}: {where} {worst:.3e} "
                            f"(ours {ours[period][where]!r}, Pyomo {cells[where]!r})")  # fmt: skip
        del fam, pyo
    assert not over, "\n".join(over)
