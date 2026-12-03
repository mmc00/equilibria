"""The recipe's solver scales every row by its own size, so a row of a tiny
flow is solved to the same relative accuracy as a large one. VXMD(Rice, CHN,
CHN) = 2e-6 in gtap6_10x7 (basedata.har): an absolute 1e-10 tolerance left it
2.7 % off in a 2-step numeraire run (0.88 points after Richardson)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from equilibria.templates.gtap6.calibration import SCALE, calibrate
from equilibria.templates.gtap6.data import VALUES, load_gtap6
from equilibria.templates.gtap6.template import Gtap6, run_exercise


def test_tiny_flow_holds_homogeneity() -> None:
    ex = run_exercise("gtap6_10x7", "numeraire_std", steps=2)
    m = ex.model
    key = ("CHN", "Rice.CHN")  # qxs(Rice, CHN, CHN)
    check = m.value("QXS", key, "check")
    for period in ("step_1", "step_2"):
        assert m.value("QXS", key, period) == pytest.approx(check, rel=1e-9)


def test_newton_matches_ipopt_3x3() -> None:
    """The default sparse Newton and IPOPT reach the same point (one tariff
    run, 2 steps): the switch changes the speed, not the root."""
    from equilibria.templates.gtap6.recipe import ipopt_relative, newton_relative

    newton = newton_relative()
    a = run_exercise("gtap6_3x3", "tariff_std", steps=2, solver=newton).model
    b = run_exercise("gtap6_3x3", "tariff_std", steps=2, solver=ipopt_relative()).model
    stats = newton.stats  # type: ignore[attr-defined]
    assert len(stats) == 3 and all(s["rel"] < 1e-10 for s in stats)
    for name in ("QO", "PM", "QXS", "U"):
        for k, v in a.values(name, "step_2").items():
            assert v == pytest.approx(b.value(name, k, "step_2"), rel=1e-8, abs=1e-14)


class _Shrunk(Gtap6):
    """3x3 with every value multiplied by one factor (``DPSM`` is a sum of
    shares, not a value): the data stay balanced and the economy is the same
    up to the unit, but its smallest live trade flow is 1e-24 after
    ``SCALE``, as VXMD(Rice, PER, COL) is in gtap6_20x41."""

    def calibration(self) -> Any:
        d = load_gtap6(self.dataset)
        f = 1e-24 / (d.vxmd[d.vxmd > 0].min() * SCALE)
        values = {k: getattr(d, k) * f for k in VALUES if k != "dparsum"}
        return calibrate(replace(d, **values))


def test_tiny_flows_solve_to_relative_precision() -> None:
    """A row whose live terms are all below 1e-14 is scaled by its own size
    like any other: only a row of exact zeros keeps scale 1. The shrunk 3x3
    is the same economy in another unit, so a tariff run must give the same
    growth of every cell as the plain 3x3."""
    from equilibria.core.exercise import Exercise
    from equilibria.templates.gtap6.cmf import load_run
    from equilibria.templates.gtap6.recipe import gtap6_path
    from equilibria.templates.gtap6.template import levels_shock

    run = load_run("gtap6_3x3", "tariff_std")
    plain = run_exercise("gtap6_3x3", "tariff_std", steps=2).model
    ex = Exercise(_Shrunk(dataset="gtap6_3x3", closure=run.closure),
                  gtap6_path(steps=2), shock=levels_shock(run.shocks))  # fmt: skip
    ex.run()
    tiny = ex.model
    assert tiny is not None
    dead = plain.exogenous()
    moved = 0
    for name in ("QXS", "QO", "QPT", "PM", "PS"):
        for k, v in plain.values(name, "step_2").items():
            if (name, k) in dead:
                continue
            g = v / plain.value(name, k, "check")
            moved += abs(g - 1) > 1e-6
            assert tiny.value(name, k, "step_2") / tiny.value(
                name, k, "check"
            ) == pytest.approx(g, rel=1e-9), (name, k)
    assert moved  # the tariff moves something


def test_freeing_nlps_changes_no_bit() -> None:
    """Each period's NLP is freed once the next is built, and the K path is
    freed before the 2K path runs: the Richardson result is bit-identical to
    the run that keeps every NLP alive (the old behaviour). The direct LU
    on both: multithreaded MUMPS is not bit-reproducible run to run (5e-8
    raw at 3x3, the 1e-10 relative tolerance times 100; exact on one
    thread)."""
    from equilibria.templates.gtap6.parity import richardson_run
    from equilibria.templates.gtap6.recipe import newton_relative

    def free() -> Any:
        return newton_relative(linsolve="direct")

    def keep() -> Any:
        return newton_relative(linsolve="direct", keep_nlps=True)

    a, va = richardson_run("gtap6_3x3", "tariff_std", solver=free)
    b, vb = richardson_run("gtap6_3x3", "tariff_std", solver=keep)
    assert a.keys() == b.keys()
    for name, (kind, raw) in a.items():
        assert kind == b[name][0]
        assert np.array_equal(np.asarray(raw), np.asarray(b[name][1])), name
    for h, (base, growth) in va.items():
        assert np.array_equal(base, vb[h][0]) and np.array_equal(growth, vb[h][1]), h


def test_fisher_variant_solves() -> None:
    """The Fisher rows at ``check`` are logs of ratios that are 1 up to
    rounding (2e-16): they are rows of nothing and keep scale 1, or the
    solve divides rounding noise by itself and never converges."""
    ex = run_exercise("gtap6_3x3", "tariff_unemp", steps=1, divisia="fisher")
    assert all(v["code"] == "optimal" for p, v in ex.codes.items() if p != "base")


def test_scaled_jacobian_keeps_its_pattern() -> None:
    """MUMPS factors on the pattern of its first matrix: a Jacobian entry
    that is 0 at one point must stay stored, or the next factorization fails
    and the Newton falls back to gradient steps (20x41 prod_unemp stalled)."""
    import scipy.sparse as sp

    from equilibria.templates.gtap6.recipe import scaled_rows

    jac = sp.coo_matrix(
        (np.array([1.0, 0.0, 2.0]), (np.array([0, 0, 1]), np.array([0, 1, 1]))),
        shape=(2, 2),
    )
    out = scaled_rows(jac, np.array([2.0, 4.0]))
    assert out.nnz == 3
    assert np.allclose(out.toarray(), [[0.5, 0.0], [0.0, 0.5]])


def test_no_factorization_fails_3x3() -> None:
    """With MUMPS (when PyMUMPS imports), no factorization of a 3x3 tariff
    run fails: before the fix 3 did, each a gradient step."""
    pytest.importorskip("mumps")
    from equilibria.templates.gtap6.recipe import newton_relative

    s = newton_relative(linsolve="mumps")
    run_exercise("gtap6_3x3", "tariff_std", steps=2, solver=s)
    assert [p["factor_failures"] for p in s.stats] == [0, 0, 0]  # type: ignore[attr-defined]
