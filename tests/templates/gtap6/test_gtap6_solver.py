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
