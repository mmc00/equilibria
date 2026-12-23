"""GTAP 6.2 on the family backend (JAX, no Pyomo model) through the core
driver: the ladder of the port-to-jax skill.

GTAP 6.2's base is the calibrated point read from a float32 HAR, never solved:
its rows are off by the data's rounding (2.2e-6 on gtap6_3x3, 1.4e-6 on
gtap6_10x7, the same on Pyomo), and ``check`` absorbs that noise. So rung 1
proves the recording against the Pyomo rows at the base, row by row, and
rung 2 bounds ``check`` against ``base`` by that noise, not by 1e-9.
"""

from __future__ import annotations

from typing import Any, cast

import pytest

pytest.importorskip("jax")

import numpy as np  # noqa: E402
import pyomo.environ as pyo  # noqa: E402

from equilibria.templates.gtap6.recipe import newton_family_relative  # noqa: E402
from equilibria.templates.gtap6.template import Gtap6, run_exercise  # noqa: E402
from tests.family.test_family_e2e import _spies  # noqa: E402

# |row| at the base on both backends: the HAR's float32 rounding
# Rung 2 bound, check against base (maintainer, 2026-12-04; design of change
# gtap6-jax, Decision 2): the base point does not solve the rows exactly because
# the GTAP 6 HAR data are float32 (base residual 1.78e-6 on 3x3 and 1.40e-6 on
# 10x7, identical on the Pyomo route; 2.22e-6 on the GTAP 10A 3x3, MAR-326), so check solves to within 1.1e-6 of base
# on both backends; 1e-5 is above that measured gap, and simple_open's 1e-9
# cannot hold here.
CHECK_BOUND = 1e-5
BASE_NOISE = {"gtap6_3x3": 2.2197564479853327e-06, "gtap6_10x7": 2.1007129902272936e-06}


def _cells(m: Any, period: str) -> dict[tuple[str, tuple], float]:
    return {(n, i): m.value(n, i, period) for n, i in m.cells(period)}


def _index(i: Any) -> tuple:
    return i if isinstance(i, tuple) else (() if i is None else (i,))


@pytest.mark.parametrize(
    ("dataset", "closure"),
    [("gtap6_3x3", "std"), ("gtap6_3x3", "unemp"), ("gtap6_10x7", "std")],
)
def test_base_rows_are_the_pyomo_rows(dataset: str, closure: Any) -> None:
    """Rung 1: the same active rows and fixed cells as the Pyomo single-period
    model, every row equal at the base."""
    fam = Gtap6(dataset=dataset, closure=closure, backend="family").build(("base",))
    ps = fam.period_system("base")
    f = ps.system.F(ps.x0())
    keys = [(n, idx) for n, recs in fam.backend.records.items() for idx, _ in recs]
    ours = {k: float(v) for k, v, a in zip(keys, f, ps.active, strict=True) if a}
    pm: Any = Gtap6(dataset=dataset, closure=closure).period_model()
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
    assert fam.residual("base") == pytest.approx(BASE_NOISE[dataset], rel=1e-9)


def test_check_returns_the_base() -> None:
    """Rung 2: ``check`` and every step solve to a relative 1e-10; ``check``
    is ``base`` within ``CHECK_BOUND`` = 1e-5 (maintainer, 2026-12-04): the
    base does not solve the rows exactly because the GTAP 6 HAR data are
    float32 (base residual 1.78e-6 on 3x3, 1.40e-6 on 10x7, identical on
    Pyomo; 2.22e-6 on the GTAP 10A 3x3, MAR-326), so check lands within 1.1e-6 of base on both backends; 1e-5 is
    above that measured gap, and simple_open's 1e-9 cannot hold here."""
    solver = newton_family_relative()
    ex = run_exercise("gtap6_3x3", "numeraire_std", steps=2, solver=solver,
                      backend="family")  # fmt: skip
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


def test_numeraire_moves_every_price_by_one_percent() -> None:
    """Homogeneity on the family backend: the numeraire run moves every live
    price by 1 % and no quantity (``test_gtap6_template.test_homogeneity``)."""
    ex = run_exercise("gtap6_3x3", "numeraire_std", steps=2, backend="family")
    m = ex.model
    last, dead = m.periods[-1], m.exogenous()
    for name in ("PM", "PS", "PFOB", "PCIF", "PPT"):
        for k, v in m.values(name, last).items():
            if (name, k) not in dead:
                c = m.value(name, k, "check")
                assert v == pytest.approx(1.01 * c, rel=1e-9, abs=1e-14), (name, k)
    for name in ("QO", "QXS", "QPT", "QFT", "U", "UP", "UG"):
        for k, v in m.values(name, last).items():
            if (name, k) not in dead:
                c = m.value(name, k, "check")
                assert v == pytest.approx(c, rel=1e-9, abs=1e-14), (name, k)


def test_no_pyomo_model_built_in_a_run() -> None:
    """Rung 3."""
    with _spies() as calls:
        run_exercise("gtap6_3x3", "tariff_std", steps=2, backend="family")
    assert calls == {"ConcreteModel": 0, "PyomoNLP": 0, "identify_variables": 0}


def test_runs_do_not_leak() -> None:
    """Rung 4: two runs, two models, the same numbers; a later run starts from
    the calibration, not from the shocked one."""
    first = run_exercise("gtap6_3x3", "tariff_std", steps=2, backend="family")
    second = run_exercise("gtap6_3x3", "tariff_std", steps=2, backend="family")
    assert first.model is not second.model
    # 1e-12, not equality: MUMPS sums in OpenMP threads, and on a loaded machine
    # two identical runs differ in the last bit (1e-16 seen, 2026-12-04; equal with
    # OMP_NUM_THREADS=1). A leak moves cells far more. Same bound as GTAP 7's
    # test_other_closures_in_the_same_process_do_not_leak.
    assert _cells(first.model, "step_2") == pytest.approx(
        _cells(second.model, "step_2"), rel=1e-12, abs=1e-12
    )
    other = run_exercise("gtap6_3x3", "numeraire_std", steps=2, backend="family")
    assert _cells(other.model, "base") == _cells(first.model, "base")
    assert _cells(other.model, "check") == pytest.approx(_cells(first.model, "check"))
    t = Gtap6(backend="family")
    a, b = t.build(("base", "check")), t.build(("base", "check"))
    assert a is not b and a.mp is not b.mp
    assert np.array_equal(a.mp.vars["QO"].value, b.mp.vars["QO"].value)


def test_pyomo_default_unchanged() -> None:
    """Rung 4: Pyomo stays the default backend and solver."""
    from equilibria.templates.gtap6.recipe import newton_family_relative as fam

    assert Gtap6().backend == "pyomo"
    solve = Gtap6().default_recipe().plans["shock"].solver
    assert getattr(solve, "__qualname__", "").startswith("newton_relative")
    solve = Gtap6(backend="family").default_recipe().plans["shock"].solver
    assert getattr(solve, "__qualname__", "").startswith(fam.__name__)


def test_default_recipe_solves_the_family_model() -> None:
    """The quickstart's call: ``gtap6_path()`` with no solver picks the family
    Newton for a family model (it used to hand it the Pyomo Newton, which
    failed on ``.pyomo``), and lands on the Pyomo route's welfare."""
    from equilibria.gtap6 import (
        ClosureConfig,
        Exercise,
        gtap6_path,
        load,
        results,
        shock,
    )

    data = load("gtap6_3x3")
    closure = ClosureConfig.std()
    ex = Exercise(
        Gtap6(dataset=data, closure=closure, backend="family"),
        gtap6_path(),
        shock=shock({"tms": {("Food", "EU_28", "ROW"): -10.0}}, data, closure),
    )
    ex.run()
    ev = results(ex).summary["EV"]
    assert ev["EU_28"] == pytest.approx(9448.0580, abs=1e-3)  # the quickstart's
