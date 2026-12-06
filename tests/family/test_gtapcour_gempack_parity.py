"""GTAPCOUR on the family backend (JAX) against every recorded run and against
the Pyomo route, cell by cell (port-to-jax step 10; change gtapcour-jax).

- ``test_family_matches_gempack``: the K and 2K paths combined by Richardson
  (``parity.steps_for(..., "family")``: 4/8, 16/32 for the five FTA runs) and
  compared by ``parity.compare_run`` at the maintainer's tolerance with no
  cell exception: on JAX the FTA runs walk 16/32 steps and qiw(sgp,MOR) is
  inside the tolerance (maintainer, 2026-12-06). The same run checks that the
  shock moves the model, ours and the reference's.
- ``test_family_matches_pyomo``: every cell of every period of the 4-step path
  within 1e-9 of ``|JAX - Pyomo| / max(|Pyomo|, 1)`` (maintainer, 2026-12-06,
  as gtap6).

Three runs go to PR CI (endow_enfenr, mlnefetr, ftenfenr) and one Pyomo
comparison (endow_enfenr); the rest are ``slow`` (maintainer, 2026-12-06).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("jax")

from equilibria.templates.gtap6.blocks import CARRY  # noqa: E402
from equilibria.templates.gtapcour.cmf import (  # noqa: E402
    experiments,
    load_run,
    reference_run,
)
from equilibria.templates.gtapcour.data import load_gtapcour  # noqa: E402
from equilibria.templates.gtapcour.parity import (  # noqa: E402
    compare_run,
    read_reference,
    richardson_run,
    steps_for,
)
from equilibria.templates.gtapcour.template import (  # noqa: E402
    levels_shock,
    run_exercise,
)
from tests.templates.gtapcour.test_gtapcour_parity import COUNTS  # noqa: E402

DS = "gtapcour_28x3"
TOL_PYOMO = 1e-9  # |JAX - Pyomo| / max(|Pyomo|, 1), maintainer 2026-12-06
# a shock moves the model: ours at least 1e-3 (scaled as TOL_PYOMO), the
# reference's percent cells at least 0.1 points
MOVES_OURS = 1e-3
MOVES_REF = 0.1
IN_CI = ("endow_enfenr", "mlnefetr", "ftenfenr")


def _case(e: str, ci: tuple[str, ...]) -> Any:
    return pytest.param(e, id=e, marks=() if e in ci else pytest.mark.slow)


Cells = dict[tuple[str, tuple], float]


def _cells(m: Any) -> dict[str, Cells]:
    return {
        t: {(n, i): v for n in m.var_names() for i, v in m.values(n, t).items()}
        for t in m.periods
    }


@pytest.mark.needs_mumps
@pytest.mark.parametrize("experiment", [_case(e, IN_CI) for e in experiments(DS)])
def test_family_matches_gempack(experiment: str) -> None:
    steps = steps_for(DS, experiment, "family")
    last: dict[str, Cells] = {}

    def keep(k: int, m: Any) -> None:
        if k == steps[-1]:
            last.update(_cells(m))

    ours, values, ends = richardson_run(DS, experiment, backend="family", keep=keep)
    gaps = compare_run(ours, load_gtapcour(DS), DS, experiment, values, ends,
                       exceptions={})  # fmt: skip
    compared = sum(v.compared for v in gaps.by_var.values())
    assert (compared, sum(gaps.excluded.values())) == COUNTS
    assert gaps.exceptions == {}
    over = gaps.over_tolerance()
    assert not over, "\n".join(over)

    # the shock moves the model, ours and the reference's
    shocks = levels_shock(load_run(DS, experiment).shocks)
    shocked = {(n, key) for n, cells in shocks.items() for key in cells}
    check, end = last["check"], last[f"step_{steps[-1]}"]
    moved = max(
        abs(v - check[c]) / max(abs(check[c]), 1.0)
        for c, v in end.items()
        if c not in shocked and c[0] not in CARRY
    )
    assert moved > MOVES_OURS, f"the shock moved our model by {moved:.2e}"
    pct = {n for n, (kind, _) in ours.items() if kind == "pct"}
    ref = read_reference(reference_run(DS, experiment))
    theirs = max(
        float(np.abs(x).max()) for n, (_, x) in ref.items() if n in pct and x.size
    )
    assert theirs > MOVES_REF, f"the reference's largest percent change is {theirs:.2e}"


@pytest.mark.needs_mumps
@pytest.mark.needs_asl
@pytest.mark.parametrize(
    "experiment", [_case(e, ("endow_enfenr",)) for e in experiments(DS)]
)
def test_family_matches_pyomo(experiment: str) -> None:
    fam = run_exercise(DS, experiment, steps=4, backend="family")
    pyo = run_exercise(DS, experiment, steps=4)
    for ex in (fam, pyo):
        assert {o["code"] for t, o in ex.codes.items() if t != "base"} == {"optimal"}
    ours, theirs = _cells(fam.model), _cells(pyo.model)
    assert ours.keys() == theirs.keys()
    over: list[str] = []
    for period, cells in theirs.items():
        assert ours[period].keys() == cells.keys(), period
        worst, where = 0.0, next(iter(cells))
        for cell, y in cells.items():
            d = abs(ours[period][cell] - y) / max(abs(y), 1.0)
            if not d <= worst:  # a NaN lands here too
                worst, where = d, cell
        if not worst <= TOL_PYOMO:
            over.append(f"{period}: {where} {worst:.3e} "
                        f"(ours {ours[period][where]!r}, Pyomo {cells[where]!r})")  # fmt: skip
    assert not over, "\n".join(over)
