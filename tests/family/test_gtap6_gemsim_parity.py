"""GTAP 6.2 on the family backend (JAX) against every recorded GEMSIM run and
against the Pyomo route, cell by cell (port-to-jax step 10; change gtap6-jax).

- GEMSIM: the K = 2 and K = 4 paths combined by Richardson and compared by
  ``parity.compare_run``, unchanged: every percent and Divisia cell within
  1e-4 points, every updated.har value within 1e-5 relative, VIWS against the
  updated identity (maintainer, 2026-12-03), the same counts and cell
  exceptions as the Pyomo parity test.
- Pyomo: every cell of every period of both paths within 1e-9 of
  ``|JAX - Pyomo| / max(|Pyomo|, 1)`` (maintainer, 2026-12-04; measured worst
  8.2e-11 at 16718a10, 10x7 prod, ``PFACTREAL(Land,USA)``).
- Each shock moves the model: from ``check`` to the last step, in our run and
  in GEMSIM's, far beyond those bounds (a no-op shock or reference cannot pass).

gtap6_20x41 is ``slow`` (local only, about 4 to 8 GiB and minutes per run on
JAX; MUMPS, as scipy's LU does not fit it) and is compared with GEMSIM only:
the Pyomo route is past its 3-minute cap there (ADR-0014).

The family run of a case is made once (a module-scoped fixture) and shared by
its tests; the Pyomo paths likewise.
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

SLOW = [pytest.mark.slow, pytest.mark.needs_mumps]
CASES = [
    pytest.param((ds, e), id=f"{ds}-{e}", marks=SLOW if ds == "gtap6_20x41" else ())
    for ds in ("gtap6_3x3", "gtap6_10x7", "gtap6_20x41")
    for e in experiments(ds)
]
PERIODS = [
    (k, p)
    for k in STEPS
    for p in ("base", "check", *(f"step_{i}" for i in range(1, k + 1)))
]

Cells = dict[tuple[str, tuple], float]


def _cells(m: Any) -> dict[str, Cells]:
    return {
        t: {(n, i): v for n in m.var_names() for i, v in m.values(n, t).items()}
        for t in m.periods
    }


@pytest.fixture(scope="module", params=CASES)
def family(request: pytest.FixtureRequest) -> dict[str, Any]:
    """One family run of a case: the Richardson result and values, and every
    cell of both paths."""
    dataset, experiment = request.param
    paths: dict[int, dict[str, Cells]] = {}

    def keep(k: int, m: Any) -> None:
        paths[k] = _cells(m)

    ours, values = richardson_run(
        dataset, experiment, steps=STEPS, backend="family", keep=keep
    )
    return {"dataset": dataset, "experiment": experiment, "ours": ours,
            "values": values, "paths": paths}  # fmt: skip


@pytest.fixture(scope="module")
def pyomo(family: dict[str, Any]) -> dict[int, dict[str, Cells]]:
    """The Pyomo route's two paths of the same case (``newton_relative``)."""
    out = {}
    for k in STEPS:
        ex = run_exercise(family["dataset"], family["experiment"], steps=k)
        assert {o["code"] for t, o in ex.codes.items() if t != "base"} == {"optimal"}
        out[k] = _cells(ex.model)
    return out


def test_family_matches_gemsim(family: dict[str, Any]) -> None:
    dataset, experiment = family["dataset"], family["experiment"]
    gaps = compare_run(family["ours"], load_gtap6(dataset), dataset, experiment,
                       values=family["values"])  # fmt: skip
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


@pytest.mark.needs_mumps
@pytest.mark.needs_asl
@pytest.mark.parametrize(
    ("k", "period"), PERIODS, ids=[f"K{k}-{p}" for k, p in PERIODS]
)
def test_family_matches_pyomo(
    family: dict[str, Any], request: pytest.FixtureRequest, k: int, period: str
) -> None:
    if family["dataset"] == "gtap6_20x41":
        pytest.skip("Pyomo is past its 3-minute cap on gtap6_20x41 (ADR-0014)")
    theirs = request.getfixturevalue("pyomo")[k][period]
    ours = family["paths"][k][period]
    assert ours.keys() == theirs.keys()
    worst, where = 0.0, None
    for cell, y in theirs.items():
        d = abs(ours[cell] - y) / max(abs(y), 1.0)
        if not d <= worst:  # a NaN fails here too
            worst, where = d, cell
    assert worst <= TOL_PYOMO, f"{where}: {worst:.3e} (ours {ours[where]!r}, " \
        f"Pyomo {theirs[where]!r})"  # fmt: skip


def test_each_shock_moves_the_model(family: dict[str, Any]) -> None:
    dataset, experiment = family["dataset"], family["experiment"]
    shocked = {(n, key) for n, cells in levels_shock(load_run(dataset, experiment).shocks).items()
               for key in cells}  # fmt: skip
    k = STEPS[-1]
    check, last = family["paths"][k]["check"], family["paths"][k][f"step_{k}"]
    moved = max(
        abs(v - check[c]) / max(abs(check[c]), 1.0)
        for c, v in last.items()
        if c not in shocked and c[0] not in CARRY
    )
    assert moved > MOVES_OURS, moved
    pct = {n for n, (kind, _) in family["ours"].items() if kind == "pct"}
    ref = read_reference(dataset, experiment)
    theirs = max(
        float(np.abs(x).max()) for n, (_, x) in ref.items() if n in pct and x.size
    )
    assert theirs > MOVES_GEMSIM, theirs
