"""``equilibria.gtap.results``: GEMPACK-named % changes, EV and a summary of a solved exercise.

The tables are ``gtap7_side.gempack_pct`` of the model levels (the rule AlterTax is
gated with against GEMPACK) and the EV is ``regional_ev`` (gated against GEMPACK's EV
on Burfisher): ``results`` adds no translation of its own.
"""

from __future__ import annotations

import copy
import importlib.util
import logging
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from equilibria.blocks.gtap._derived_params import xscale_data
from equilibria.compare.gtap7_report import REPORT_DIMS
from equilibria.compare.gtap7_side import gempack_pct, model_levels
from equilibria.gtap import load, results
from equilibria.gtap._results import GTAPResults
from equilibria.templates.gtap.welfare_regional import regional_ev

ROUTE = ("USA", "MFG", "ROW")


@pytest.fixture(scope="module")
def ex():
    from equilibria.core.exercise import Exercise
    from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig
    from equilibria.templates.gtap.recipe import gtap_static
    from equilibria.templates.gtap.template import GTAP

    e = Exercise(
        GTAP(load("nus333"), GTAPClosureConfig.gtap_default(), residual_region="ROW"),
        gtap_static("gtap", solve_check=True),
        shock={"imptx": {ROUTE: 10.0}},
    )
    codes = e.run()
    assert codes["shock"]["code"] == "optimal"
    return e


@pytest.fixture(scope="module")
def res(ex) -> GTAPResults:
    return results(ex)


def _want(ex):
    p = ex.template.params
    return gempack_pct(model_levels(ex.model.pyomo), dict(xscale_data(p, p.sets)))[0]


pytestmark = [pytest.mark.needs_path, pytest.mark.needs_asl]


def test_tables_equal_gempack_pct(ex, res) -> None:
    want = _want(ex)
    # the rest are gtap7_report's (tests/gtap/test_results_every_variable.py)
    assert set(res.tables) - set(want) <= set(REPORT_DIMS)
    assert set(want) <= set(res.tables)
    for var, cells in want.items():
        t = res.tables[var]
        assert list(t.columns) == ["pct"]
        if t.index.names == [None]:  # a scalar (pfactwld): one row
            got = {(): float(t["pct"].iloc[0])}
        else:
            got = {
                (k if isinstance(k, tuple) else (k,)): x for k, x in t["pct"].items()
            }
        assert got == cells, var


def test_table_index_uses_gempack_sets(res) -> None:
    assert list(res.tables["qxs"].index.names) == ["COMM", "REG", "REG"]
    assert list(res.tables["qo"].index.names) == ["ACTS", "REG"]
    assert res.tables["qxs"].loc[("MFG", "USA", "ROW"), "pct"] < 0  # the taxed route


def test_ev_equals_regional_ev(ex, res) -> None:
    assert res.ev.to_dict() == regional_ev(ex.model.pyomo, "shock", "check")
    assert res.ev.name == "EV"


def test_summary_has_every_region(ex, res) -> None:
    s = res.summary
    assert list(s.index) == list(ex.template.params.sets.r)
    assert list(s.columns) == ["EV", "qgdp", "exports", "imports"]
    assert s["qgdp"].to_dict() == res.tables["qgdp"]["pct"].to_dict()
    assert s["EV"].to_dict() == res.ev.to_dict()


def test_summary_trade_is_total_xw(ex, res) -> None:
    from pyomo.environ import value

    m = ex.model.pyomo

    def total(r, t, out):
        return sum(
            value(m.xw[(s, i, d, t)])
            for (s, i, d, tt) in m.xw
            if tt == t and (s if out else d) == r
        )

    for r in ex.template.params.sets.r:
        for col, out in (("exports", True), ("imports", False)):
            want = 100 * (total(r, "shock", out) / total(r, "check", out) - 1)
            assert res.summary.loc[r, col] == pytest.approx(want, rel=1e-12)


def test_repr_prints_the_summary(res) -> None:
    assert repr(res) == repr(res.summary)
    assert "<table" in res._repr_html_()


def test_before_run_raises() -> None:
    ex = SimpleNamespace(
        model=None, codes=None, template=SimpleNamespace(backend="pyomo")
    )
    with pytest.raises(RuntimeError, match="run the exercise first"):
        results(ex)


def test_run_that_raised_midway_raises(ex) -> None:
    """``run()`` leaves the model on ``ex`` before it solves: a run that raised has a
    model but no codes, and its levels are not a solution."""
    broken = SimpleNamespace(
        model=ex.model, codes=None, template=ex.template, recipe=ex.recipe
    )
    with pytest.raises(RuntimeError, match="did not finish"):
        results(broken)


def test_exercise_keeps_its_codes(ex) -> None:
    assert ex.codes["shock"]["code"] == "optimal"


@pytest.mark.parametrize(
    "code", ["infeasible", "error: RuntimeError: Unable to import path_capi_python"]
)
def test_a_period_that_did_not_solve_raises(ex, code) -> None:
    """Without PATH the Pyomo route's shock is an error and its levels are the
    check's: results() used to log a WARNING and return 0 % everywhere (MAR-341)."""
    bad = copy.copy(ex)
    bad.codes = {**ex.codes, "shock": {"code": code, "residual": 1.0}}
    with pytest.raises(RuntimeError, match=r"shock \(") as err:
        results(bad)
    assert code in str(err.value)


@pytest.fixture(scope="module")
def johansen_ex():
    from equilibria.core.exercise import Exercise
    from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig
    from equilibria.templates.gtap.recipe import gtap_static
    from equilibria.templates.gtap.template import GTAP

    e = Exercise(
        GTAP(load("nus333"), GTAPClosureConfig.gtap_default(), residual_region="ROW"),
        gtap_static("gtap", solve_check=True, shock_method="johansen"),
        shock={"imptx": {ROUTE: 10.0}},
    )
    e.run()
    return e


def test_johansen_uses_the_linear_translation(johansen_ex) -> None:
    """A Johansen solution is compared with GEMPACK through ``equilibria_side(...,
    linear=True)`` (``compare_gempack_levels.run``); ``results`` reads the method from
    the recipe and uses the same translation."""
    p = johansen_ex.template.params
    levels = model_levels(johansen_ex.model.pyomo)
    xs = dict(xscale_data(p, p.sets))
    want = gempack_pct(levels, xs, linear=True)[0]
    assert (
        want["pr"] != gempack_pct(levels, xs)[0]["pr"]
    )  # the test can tell them apart
    got = results(johansen_ex).tables["pr"]["pct"].to_dict()
    assert got == want["pr"]


@pytest.fixture(scope="module")
def family_ex(tmp_path_factory):
    from equilibria.core.exercise import Exercise
    from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig
    from equilibria.templates.gtap.recipe import gtap_static
    from equilibria.templates.gtap.template import GTAP
    from tests.family._period_levels import solver_env

    # the family road takes "direct" where MUMPS is not installed; so does the test
    linsolve = "mumps" if importlib.util.find_spec("mumps") else "direct"
    env = {
        "EQUILIBRIA_GTAP_SOLVER": "scipy_newton_tr",
        "EQUILIBRIA_GTAP_TR_LINSOLVE": linsolve,
    }
    with solver_env(env):
        e = Exercise(
            GTAP(
                load("nus333"),
                GTAPClosureConfig.gtap_default(),
                residual_region="ROW",
                backend="family",
                cache_root=tmp_path_factory.mktemp("records"),
                jax_cache=False,
            ),
            gtap_static("gtap", solve_check=True),
            shock={"imptx": {ROUTE: 10.0}},
        )
        codes = e.run()
    assert codes["shock"]["code"] == "optimal"
    return e


def _load_levels(m, mp) -> None:
    """Every cell of the family arrays into the Pyomo model ``m`` (same names)."""
    for name, v in mp.vars.items():
        comp = getattr(m, name, None)
        if comp is None:
            continue
        for k, x in zip(v.keys, v.value, strict=True):
            key = k if len(k) > 1 else k[0]
            if key in comp:
                comp[key].set_value(float(x), skip_validation=True)


def test_family_ev_equals_regional_ev(ex, res, family_ex, caplog) -> None:
    """On the family backend the tables come from ``family_levels`` and the EV from
    ``family_regional_ev``: no WARNING, the family arrays left as they were, and the EV
    Pyomo's ``regional_ev`` gives on the same levels (a fresh Pyomo model, so the PATH
    levels of ``ex`` stay for the other tests; the two solvers alone differ ~1e-7)."""
    from equilibria.core.exercise import Exercise

    mp = family_ex.model.mp
    before = {n: mp.vars[n].value.copy() for n in ("regy", "u", "pa", "xaa")}
    with caplog.at_level(logging.WARNING, logger="equilibria.gtap._results"):
        r = results(family_ex)
    assert not caplog.records
    for n, v in before.items():
        np.testing.assert_array_equal(mp.vars[n].value, v)
    same = Exercise(ex.template, ex.recipe, shock={"imptx": {ROUTE: 10.0}})
    same.run()
    m = cast(Any, same.model).pyomo
    _load_levels(m, mp)
    want = regional_ev(m, "shock", "check")
    assert set(r.ev.index) == set(want)
    for reg, x in want.items():
        assert r.ev[reg] == pytest.approx(x, rel=1e-12, abs=1e-15), reg
    on_pyomo = results(same)
    for var in res.tables:
        pd.testing.assert_frame_equal(r.tables[var], on_pyomo.tables[var], rtol=1e-12)


def test_a_level_at_the_rounding_of_the_solver_isno_flow():
    """The solver leaves 1e-24 where the data has no flow: that cell reports 0, not
    -100 %. A flow as small that the data does have keeps its change."""
    from equilibria.compare.gtap7_side import no_flow

    noise = {("base", "k"): 0.0, ("check", "k"): 8.6e-24}
    assert no_flow(noise, "check", "k")
    assert no_flow({("check", "k"): 0.0}, "check", "k")
    assert not no_flow({("base", "k"): 8.0e-24, ("check", "k"): 8.6e-24}, "check", "k")
    assert not no_flow({("base", "k"): 0.0, ("check", "k"): 2.6e-11}, "check", "k")
