"""``ClosureConfig.unemp``: the unemployment closure by name, with no ``@overwrite``.

TBL65B (Burfisher): ``swap qe("LABOR","USA") = pebfactreal("LABOR","USA")`` and
``to(MFG,MFG,USA) = -10.9414``. The oracle is the GAMS one of
``test_nus333_tbl65b_unemployment.py`` (within 0.002 pp of GEMPACK).
"""

from __future__ import annotations

import importlib.util
import math
from typing import cast

import pytest
from tests.templates.gtap.test_nus333_tbl65b_unemployment import ORACLE, TOL_PP

from equilibria.blocks.gtap import ShockBlock, overwrite
from equilibria.gtap import GTAP, ClosureConfig, Exercise, gtap_static, load, results
from equilibria.gtap._shock import shock

pytestmark = pytest.mark.integration

UNEMP = ClosureConfig.unemp({"LABOR": ["USA"]})
FAMILY_ENV = {
    "EQUILIBRIA_GTAP_SOLVER": "scipy_newton_tr",
    # what the family road takes by itself: "direct" where MUMPS is not installed
    "EQUILIBRIA_GTAP_TR_LINSOLVE": (
        "mumps" if importlib.util.find_spec("mumps") else "direct"
    ),
    "EQUILIBRIA_GTAP_SOLVE_NLP": "1",
}


@pytest.fixture(scope="module")
def params():
    return load("nus333")


def _exercise(params, backend: str) -> Exercise:
    return Exercise(
        GTAP(params, UNEMP, residual_region="ROW", backend=backend),
        gtap_static("gtap", solve_check=True),
        shock=shock({"to": {("MFG", "MFG", "USA"): -10.9414}}, params, UNEMP),
    )


def test_unemp_is_gtap_default_with_the_wage_fixed() -> None:
    assert UNEMP.name == "unemp"
    assert UNEMP.fixed_real_wage == {"LABOR": ("USA",)}
    assert UNEMP.savf_flag == ClosureConfig.gtap_default().savf_flag
    assert ClosureConfig.unemp({"LABOR": ["USA"]}, savf_flag="capFix").savf_flag == (
        "capFix"
    )


@pytest.mark.parametrize("backend", ["pyomo", "family"])
def test_unemp_reproduces_tbl65b(params, backend, monkeypatch) -> None:
    if backend == "family":  # the settings the family backend requires
        for k, v in FAMILY_ENV.items():
            monkeypatch.setenv(k, v)
    overwrite.clear()
    ex = _exercise(params, backend)
    codes = ex.run()
    assert not overwrite.active()
    assert codes["shock"]["code"] in (1, "optimal"), codes
    t = results(ex).tables
    # output by activity: under the standard closure (TBL65A) USA's MFG grows far less;
    # GEMPACK's qe is not a table of results() (its map has no endowment total)
    xp = cast("dict[tuple[str, str], float]", ORACLE["xp"])  # (region, activity)
    got = {("qo", (a, r)): v for (r, a), v in xp.items()}
    for (var, cell), want in got.items():
        value = float(t[var].loc[cell, "pct"])
        assert abs(value - want) < TOL_PP, (backend, var, cell, value, want)
    ev = results(ex).ev
    assert set(ev.index) == {"USA", "ROW"} and all(math.isfinite(v) for v in ev)


def test_user_hooks_survive_an_unemp_run(params) -> None:
    overwrite.clear()

    @overwrite(ShockBlock, period="shock")
    def mine(b):  # changes nothing
        pass

    try:
        _exercise(params, "pyomo").run()
        assert overwrite.registered(ShockBlock) == ["mine"]
    finally:
        overwrite.clear()


def test_hooks_removed_when_the_run_raises(params, monkeypatch) -> None:
    overwrite.clear()
    ex = _exercise(params, "pyomo")

    def boom(*a, **k):
        assert overwrite.active()  # the closure's hooks are on while building
        raise RuntimeError("boom")

    monkeypatch.setattr(ex.template, "build", boom)
    with pytest.raises(RuntimeError, match="boom"):
        ex.run()
    assert not overwrite.active()


@pytest.mark.parametrize(
    "spec, word", [({"LABUR": ["USA"]}, "LABUR"), ({"LABOR": ["USX"]}, "USX")]
)
def test_bad_factor_or_region_is_named(params, spec, word) -> None:
    with pytest.raises(ValueError, match=word):
        shock({"to": {("MFG", "MFG", "USA"): -1.0}}, params, ClosureConfig.unemp(spec))


def test_shock_on_the_freed_cell_is_refused(params) -> None:
    with pytest.raises(ValueError, match=r"qe\(LABOR,USA\).*not exogenous"):
        shock({"qe": {("LABOR", "USA"): 1.0}}, params, UNEMP)


def test_build_outside_a_run_refuses_unemp(params) -> None:
    """GTAP.build alone would build the standard closure under the name unemp."""
    overwrite.clear()
    with pytest.raises(RuntimeError, match="closure_scope"):
        GTAP(params, UNEMP, residual_region="ROW").build(("base", "check", "shock"))


def test_build_inside_closure_scope_is_fine(params) -> None:
    overwrite.clear()
    t = GTAP(params, UNEMP, residual_region="ROW")
    with t.closure_scope():
        assert t.build(("base", "check", "shock")) is not None
