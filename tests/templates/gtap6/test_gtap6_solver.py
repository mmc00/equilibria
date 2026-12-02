"""The recipe's solver scales every row by its own size, so a row of a tiny
flow is solved to the same relative accuracy as a large one. VXMD(Rice, CHN,
CHN) = 2e-6 in gtap6_10x7 (basedata.har): an absolute 1e-10 tolerance left it
2.7 % off in a 2-step numeraire run (0.88 points after Richardson)."""

from __future__ import annotations

import pytest

from equilibria.templates.gtap6.template import run_exercise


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
