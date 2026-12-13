"""GTAPCOUR on gtapcour_3x3 and gtapcour_10x10 against RunGTAP's gtapcour.exe
(MAR-290), cell by cell, on the family backend (JAX).

Both datasets are public RunGTAP data with GTAPCOUR's Cournot headers added
(data/gtapcour_datasets/tools/build_data.py); their six runs each (FTA,
multilateral -30 %, productivity, in the nefenr and enfenr closures) were
solved by gtapcour.exe on the VM at Gragg 20-40-60 (record_vm.py).
gtapcour_3x3 is BOOK3X3, with RORDELTA = 0: it is the case that runs
GlobalBank's ``rordelta=0`` form.

- ``test_family_matches_gempack``: the Hermite path (``parity.hermite_run``)
  at the maintainer's tolerance, no cell exception, and the shock moves the
  model.
- ``test_family_matches_pyomo_rordelta0``: the 4-step path of a gtapcour_3x3
  run, JAX against Pyomo within 1e-9, so the ``rordelta=0`` rows agree on both
  backends.

PR CI runs gtapcour_3x3/mlnefenr, gtapcour_10x10/ftenfenr and the Pyomo
comparison; the other runs are ``slow`` (all twelve take about 1.5 minutes on
the Mac).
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
    NODES,
    compare_run,
    hermite_run,
    read_reference,
)
from equilibria.templates.gtapcour.template import (  # noqa: E402
    levels_shock,
    run_exercise,
)
from tests.family.test_gtapcour_gempack_parity import (  # noqa: E402
    MOVES_OURS,
    MOVES_REF,
    TOL_PYOMO,
)

DATASETS = ("gtapcour_3x3", "gtapcour_10x10")
IN_CI = {("gtapcour_3x3", "mlnefenr"), ("gtapcour_10x10", "ftenfenr")}
CASES = [
    pytest.param(d, e, id=f"{d}-{e}", marks=() if (d, e) in IN_CI else pytest.mark.slow)
    for d in DATASETS
    for e in experiments(d)
]

Cells = dict[tuple[str, tuple], float]


def _cells(m: Any) -> dict[str, Cells]:
    return {
        t: {(n, i): v for n in m.var_names() for i, v in m.values(n, t).items()}
        for t in m.periods
    }


def test_six_runs_recorded_per_dataset() -> None:
    for d in DATASETS:
        assert experiments(d) == ["ftenfenr", "ftnefenr", "mlenfenr", "mlnefenr",
                                  "prod_enfenr", "prod_nefenr"], d  # fmt: skip
    assert load_gtapcour("gtapcour_3x3").base.rordelta == 0
    assert load_gtapcour("gtapcour_10x10").base.rordelta == 1


@pytest.mark.needs_mumps
@pytest.mark.parametrize(("dataset", "experiment"), CASES)
def test_family_matches_gempack(dataset: str, experiment: str) -> None:
    last: dict[str, Cells] = {}
    ours, values, ends = hermite_run(dataset, experiment,
                                     keep=lambda m: last.update(_cells(m)))  # fmt: skip
    gaps = compare_run(ours, load_gtapcour(dataset), dataset, experiment, values,
                       ends, exceptions={})  # fmt: skip
    assert sum(v.compared for v in gaps.by_var.values()) > 0
    assert gaps.exceptions == {}
    over = gaps.over_tolerance()
    assert not over, "\n".join(over)

    # the shock moves the model, ours and the reference's
    shocks = levels_shock(load_run(dataset, experiment).shocks)
    shocked = {(n, key) for n, cells in shocks.items() for key in cells}
    check, end = last["check"], last[f"step_{NODES}"]
    moved = max(
        abs(v - check[c]) / max(abs(check[c]), 1.0)
        for c, v in end.items()
        if c not in shocked and c[0] not in CARRY
    )
    assert moved > MOVES_OURS, f"the shock moved our model by {moved:.2e}"
    pct = {n for n, (kind, _) in ours.items() if kind == "pct"}
    ref = read_reference(reference_run(dataset, experiment))
    theirs = max(
        float(np.abs(x).max()) for n, (_, x) in ref.items() if n in pct and x.size
    )
    assert theirs > MOVES_REF, f"the reference's largest percent change is {theirs:.2e}"


@pytest.mark.needs_mumps
@pytest.mark.needs_asl
def test_family_matches_pyomo_rordelta0() -> None:
    ds, experiment = "gtapcour_3x3", "mlnefenr"
    fam = run_exercise(ds, experiment, steps=4, backend="family")
    pyo = run_exercise(ds, experiment, steps=4)
    for ex in (fam, pyo):
        assert {o["code"] for t, o in ex.codes.items() if t != "base"} == {"optimal"}
    ours, theirs = _cells(fam.model), _cells(pyo.model)
    assert ours.keys() == theirs.keys()
    assert ("GCGDS", ()) in theirs["check"]  # the rordelta=0 form was built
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
