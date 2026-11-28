"""Johansen with ifSUB=1 on the family route (MAR-264): every cell equals a live Pyomo
run of the same exercise through the core driver.

Burfisher's Johansen exercises are ifSUB=0 (``tests/scripts/test_run_burfisher_family.py``);
this is the other branch, on gtap7_3x3 with the route closure (ifSUB=1, capFix) and a
5 % tariff. Measured 2026-11-28: family vs Pyomo 3.2e-14 (walras), while Johansen and
the nonlinear shock differ by 4.1e-2 (pp_rai): the bound is the nonlinear one, 1e-9,
not the Burfisher Johansen 1.5e-7 (Richardson amplifies a 1e-10 solve error there)."""

from __future__ import annotations

import pytest

pytest.importorskip("jax")
pytest.importorskip("pyomo")

from tests.family._period_levels import levels, mismatches, solver_env  # noqa: E402

DATASET = "gtap7_3x3"
REL = 1e-9


def _tariff_cell(tmp_path) -> tuple:
    """The first ``imptx`` cell of the shock period (as ``test_family_e2e``)."""
    from equilibria.family.run_setup import prepare_run
    from tests.family.test_sp_arrays import _params
    from tests.family.test_squared_system import _route_closure

    p = _params(DATASET)
    _, mp = prepare_run(
        p, _route_closure(), list(p.sets.r)[-1], cache_root=tmp_path, jax_cache=False
    )
    return next(k[:-1] for k in mp.vars["imptx"].keys if k[-1] == "shock")


def _run(backend: str, cell: tuple, cache_root) -> tuple[dict, dict]:
    from equilibria.core.exercise import Exercise
    from equilibria.templates.gtap.recipe import gtap_static
    from equilibria.templates.gtap.template import GTAP
    from tests.family.test_sp_arrays import _params
    from tests.family.test_squared_system import _route_closure

    p = _params(DATASET)
    with solver_env({"EQUILIBRIA_FAMILY_CACHE": str(cache_root)}):
        ex = Exercise(
            template=GTAP(
                p,
                _route_closure(),
                residual_region=list(p.sets.r)[-1],
                backend=backend,
            ),
            recipe=gtap_static(solve_check=True, shock_method="johansen"),
            shock={"imptx": {cell: 5.0}},
        )
        out = ex.run()
    return {k: v["code"] for k, v in out.items()}, levels(ex.model)


def test_family_johansen_ifsub1_equals_pyomo(tmp_path) -> None:
    from tests.family._data import load_params

    load_params(DATASET)  # SKIP without the dataset
    cell = _tariff_cell(tmp_path / "probe")
    p_codes, want = _run("pyomo", cell, tmp_path / "pyomo")
    f_codes, got = _run("family", cell, tmp_path / "family")
    assert f_codes == p_codes and f_codes["shock"] == "optimal"
    moved = [
        k for k in want if k[2] == "shock" and want[k] != want[(k[0], k[1], "check")]
    ]
    assert moved, "the tariff moves the shock"
    bad = mismatches(got, want, REL)
    assert not bad, f"{len(bad)} of {len(want)} cells differ, first: {bad[:5]}"
