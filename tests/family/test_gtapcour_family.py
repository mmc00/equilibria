"""GTAPCOUR on the family backend (JAX, no Pyomo model) through the core
driver: the ladder of the port-to-jax skill (change gtapcour-jax).

As gtap6's, GTAPCOUR's base is the calibrated point of a float32 HAR, never
solved: rung 1 proves the recording against the Pyomo rows at the base, row by
row (the base residual is the Pyomo one), and rung 2 bounds ``check`` against
``base`` by gtap6's 1e-5, not by 1e-9.
"""

from __future__ import annotations

from typing import Any, cast

import pytest

pytest.importorskip("jax")

import numpy as np  # noqa: E402
import pyomo.environ as pyo  # noqa: E402

from equilibria.core.exercise import Exercise  # noqa: E402
from equilibria.templates.gtap6.recipe import newton_family_relative  # noqa: E402
from equilibria.templates.gtapcour.template import (  # noqa: E402
    Gtapcour,
    gtapcour_path,
    run_exercise,
)
from tests.family.test_family_e2e import _spies  # noqa: E402
from tests.family.test_gtap6_family import CHECK_BOUND  # noqa: E402

DS = "gtapcour_28x3"


def _cells(m: Any, period: str) -> dict[tuple[str, tuple], float]:
    return {(n, i): m.value(n, i, period) for n, i in m.cells(period)}


def _index(i: Any) -> tuple:
    return i if isinstance(i, tuple) else (() if i is None else (i,))


@pytest.mark.parametrize("closure", ["enfenr", "nefetr", "neuntr"])
def test_base_rows_are_the_pyomo_rows(closure: Any) -> None:
    """Rung 1: the same active rows and fixed cells as the Pyomo single-period
    model, every row equal at the base."""
    fam = Gtapcour(closure=closure, backend="family").build(("base",))
    ps = fam.period_system("base")
    f = ps.system.F(ps.x0())
    keys = [(n, idx) for n, recs in fam.backend.records.items() for idx, _ in recs]
    ours = {k: float(v) for k, v, a in zip(keys, f, ps.active, strict=True) if a}
    pm: Any = Gtapcour(closure=closure).period_model()
    theirs = {
        (c.parent_component().name.removesuffix("_con"), _index(c.index())):
        float(pyo.value(c.body) - pyo.value(c.upper))
        for c in pm.component_data_objects(pyo.Constraint, active=True)
    }  # fmt: skip
    assert ours.keys() == theirs.keys()
    assert max(abs(ours[k] - theirs[k]) for k in ours) < 1e-12
    fixed = {
        (v.parent_component().name, _index(v.index()))
        for v in pm.component_data_objects(pyo.Var)
        if v.fixed
    }
    assert fam.exogenous() == fixed
    assert {
        (n, k) for n in fam.var_names() for k in fam.fixed_cells(n, "base")
    } == fixed
    assert fam.residual("base") == pytest.approx(
        max(abs(v) for v in theirs.values()), rel=1e-9
    )


def test_check_returns_the_base() -> None:
    """Rung 2: ``check`` and every step solve to a relative 1e-10; ``check``
    is ``base`` within gtap6's ``CHECK_BOUND`` (the float32 HAR, as gtap6)."""
    solver = newton_family_relative()
    ex = run_exercise(DS, "endow_enfenr", steps=2, solver=solver, backend="family")
    assert ex.codes["base"]["code"] == "not solved"
    for period in ("check", "step_1", "step_2"):
        assert ex.codes[period]["code"] == "optimal", period
    stats = cast("Any", solver).stats
    assert [s["period"] for s in stats] == ["check", "step_1", "step_2"]
    assert all(s["rel"] < 1e-10 for s in stats)
    base, check = _cells(ex.model, "base"), _cells(ex.model, "check")
    for cell, value in base.items():
        assert check[cell] == pytest.approx(value, rel=CHECK_BOUND, abs=CHECK_BOUND), (
            cell
        )


def test_homogeneity() -> None:
    """The numeraire up 1 % on the family backend: every price up 1 %, no
    quantity and no Cournot variable moves
    (``test_gtapcour_template.test_homogeneity``)."""
    template = Gtapcour(closure="nefetr", backend="family")
    ex = Exercise(template, gtapcour_path(steps=1, solver=newton_family_relative()),
                  shock={"PFACTWLD": {(): 1.0}})  # fmt: skip
    ex.run()
    m = ex.model
    assert m is not None
    assert ex.codes is not None
    for period, out in ex.codes.items():
        assert period == "base" or out["code"] == "optimal"
    dead = m.exogenous()
    for name in ("PM", "PS", "PFOB", "PMS"):
        for k, v in m.values(name, "step_1").items():
            if (name, k) not in dead:
                c = m.value(name, k, "check")
                assert v == pytest.approx(1.01 * c, rel=1e-9, abs=1e-14), (name, k)
    for name in ("QO", "QXS", "FIRMS", "QOF", "SCALE", "ZETA", "DELAST",
                 "AC_MARKUP", "MC_MARKUP", "ENTRYSLACK", "AOALL", "DEL_TTAXR"):  # fmt: skip
        for k, v in m.values(name, "step_1").items():
            if (name, k) not in dead:
                c = m.value(name, k, "check")
                assert v == pytest.approx(c, rel=1e-9, abs=1e-12), (name, k)


def test_no_pyomo_model_built_in_a_run() -> None:
    """Rung 3."""
    with _spies() as calls:
        run_exercise(DS, "mlnefetr", steps=1, backend="family")
    assert calls == {"ConcreteModel": 0, "PyomoNLP": 0, "identify_variables": 0}


def test_runs_do_not_leak() -> None:
    """Rung 4: two runs, two models, the same numbers (1e-12: MUMPS sums in
    OpenMP threads, as gtap6's); a later run starts from the calibration."""
    first = run_exercise(DS, "prod_enfenr", steps=1, backend="family")
    second = run_exercise(DS, "prod_enfenr", steps=1, backend="family")
    assert first.model is not second.model
    assert _cells(first.model, "step_1") == pytest.approx(
        _cells(second.model, "step_1"), rel=1e-12, abs=1e-12
    )
    other = run_exercise(DS, "exptax_enfenr", steps=1, backend="family")
    assert _cells(other.model, "base") == _cells(first.model, "base")
    assert _cells(other.model, "check") == pytest.approx(_cells(first.model, "check"))
    t = Gtapcour(backend="family")
    a, b = t.build(("base", "check")), t.build(("base", "check"))
    assert a is not b and a.mp is not b.mp
    assert np.array_equal(a.mp.vars["QO"].value, b.mp.vars["QO"].value)


def test_pyomo_default_unchanged() -> None:
    """Rung 4: Pyomo stays the default backend and solver."""
    from equilibria.templates.gtap6.recipe import newton_family_relative as fam

    assert Gtapcour().backend == "pyomo"
    solve = Gtapcour().default_recipe().plans["shock"].solver
    assert getattr(solve, "__qualname__", "").startswith("newton_relative")
    solve = Gtapcour(backend="family").default_recipe().plans["shock"].solver
    assert getattr(solve, "__qualname__", "").startswith(fam.__name__)


def test_cmf_closure_same_as_named() -> None:
    """A closure given as its exogenous cells runs as the named closure."""
    from equilibria.templates.gtapcour.cmf import expected_cells, load_run
    from equilibria.templates.gtapcour.data import load_gtapcour
    from equilibria.templates.gtapcour.template import levels_shock

    run = load_run(DS, "endow_enfenr")
    cells = expected_cells("enfenr", load_gtapcour(DS))
    models = []
    for closure in ("enfenr", cells):
        ex = Exercise(Gtapcour(closure=closure, backend="family"),
                      gtapcour_path(steps=1, solver=newton_family_relative()),
                      shock=levels_shock(run.shocks))  # fmt: skip
        ex.run()
        models.append(_cells(ex.model, "step_1"))
    named, by_cells = models
    assert named.keys() == by_cells.keys()
    for cell, value in named.items():
        assert by_cells[cell] == pytest.approx(value, rel=1e-12, abs=1e-12), cell


def _max_gaps(gaps: Any) -> dict[str, tuple[int, float]]:
    return {n: (v.compared, v.points.value) for n, v in gaps.by_var.items()}


def test_case_by_folder_equals_by_name(tmp_path: Any) -> None:
    """A case given by folder runs and compares as the same
    case given by name."""
    import shutil
    from pathlib import Path

    from equilibria.sources import dataset_dir
    from equilibria.templates.gtapcour.cmf import gemsim_run, load_run, read_cmf_run
    from equilibria.templates.gtapcour.data import load_gtapcour
    from equilibria.templates.gtapcour.parity import compare_run, hermite_run

    case = Path(tmp_path) / "case"
    shutil.copytree(dataset_dir(DS), case)
    ref = case / "ref"
    shutil.copytree(gemsim_run(DS, "endow_enfenr"), ref)
    data = load_gtapcour(case)
    run = read_cmf_run(ref / "run.cmf", data)
    named = load_run(DS, "endow_enfenr")
    assert (run.closure, run.exogenous, run.shocks) == (
        named.closure,
        named.exogenous,
        named.shocks,
    )
    ours, values, ends = hermite_run(case, "endow_enfenr", run=run)
    by_folder = compare_run(
        ours, data, case, "endow_enfenr", values, ends, reference=ref
    )
    ours, values, ends = hermite_run(DS, "endow_enfenr")
    by_name = compare_run(ours, load_gtapcour(DS), DS, "endow_enfenr", values, ends)
    mine, theirs = _max_gaps(by_folder), _max_gaps(by_name)
    assert mine.keys() == theirs.keys()
    for name, (n, gap) in theirs.items():
        assert mine[name][0] == n, name
        # two runs of the named route differ in a gap: the family solve is not
        # bit-reproducible (2.3e-8 on Richardson, bf14ccb5); on the Hermite
        # path the node derivatives carry that noise into EV and WEV, which
        # spread by up to 4e-7 over three runs (EV of 450: 5e-10 relative;
        # change gtapcour-hermite-path)
        assert mine[name][1] == pytest.approx(gap, abs=1e-6), name


def test_path_dataset_without_run_raises(tmp_path: Any) -> None:
    with pytest.raises(ValueError, match="needs its run"):
        run_exercise(tmp_path, "x", backend="family")


def test_path_dataset_default_steps(tmp_path: Any) -> None:
    from equilibria.templates.gtapcour.parity import DEFAULT_STEPS, steps_for

    assert steps_for(tmp_path, "ftenfenr", "family") == DEFAULT_STEPS


def test_mumps_analysis_once_per_path() -> None:
    """MUMPS analyses the pattern once per solver: every later period of the
    path factors on that analysis (the pattern does not change between
    periods), as the GTAP 7 family route keeps it."""
    pytest.importorskip("mumps")
    solver = newton_family_relative(linsolve="mumps")
    run_exercise(DS, "endow_enfenr", steps=3, solver=solver, backend="family")
    stats = cast("Any", solver).stats
    assert [s["period"] for s in stats] == ["check", "step_1", "step_2", "step_3"]
    assert [s["analysed"] for s in stats] == [True, False, False, False]
    assert all(s["rel"] < 1e-10 for s in stats)


def test_default_recipe_solves_the_family_model() -> None:
    """The quickstart's call: ``gtapcour_path()`` with no solver picks the
    family Newton for a family model (it used to hand it the Pyomo Newton,
    which failed on ``.pyomo``), and lands on the quickstart's welfare."""
    from equilibria.gtapcour import (
        ClosureConfig,
        Gtapcour,
        gtapcour_path,
        load,
        results,
        shock,
    )

    data = load("gtapcour_28x3")
    closure = ClosureConfig.enfenr()
    ex = Exercise(
        Gtapcour(dataset=data, closure=closure, backend="family"),
        gtapcour_path(),
        shock=shock({"tms": {("txt", "EU", "MOR"): -50.0}}, data, closure),
    )
    ex.run()
    ev = results(ex).summary["EV"]
    assert ev["MOR"] == pytest.approx(30.0277, abs=1e-3)  # the quickstart's
