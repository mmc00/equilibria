"""simple_open keeps a prep snapshot (MAR-218): its preparation does not change
without notice, and a changed coefficient is named."""

from __future__ import annotations

from typing import Any

from tests.templates.simple_open import _prep_snapshot as snap

from equilibria.backends import prep_snapshot as ps
from equilibria.templates.simple_open import SimpleOpenEconomy


def test_prep_snapshot_unchanged() -> None:
    template, recipe, shock = snap.case_run("default")
    got = ps.take(template, recipe, shock=shock)
    problems = ps.diff(ps.load(snap.FIXTURE)["default"], got)
    assert not problems, "\n".join(problems[:40])


class _Nudged(SimpleOpenEconomy):
    """One coefficient moved by 1e-6 relative: the first household consumption
    share (alpha_H)."""

    def calibration(self) -> Any:
        cal = super().calibration()
        alpha = (
            dict(cal.values["alpha_H"])
            if isinstance(cal.values["alpha_H"], dict)
            else cal.values["alpha_H"].copy()
        )
        key = next(iter(alpha)) if isinstance(alpha, dict) else 0
        alpha[key] = alpha[key] * (1 + 1e-6)
        cal.values["alpha_H"] = alpha
        return cal


def test_a_changed_coefficient_is_named() -> None:
    template, recipe, shock = snap.case_run("default", _Nudged())
    got = ps.take(template, recipe, shock=shock)
    problems = ps.diff(ps.load(snap.FIXTURE)["default"], got)
    # simple_open writes alpha_H into the two equations that use it (utility and
    # household demand): the snapshot names them, in every call, and nothing else
    named = {line.split(": ", 1)[1] for line in problems}
    calls = {line.split(": ", 1)[0] for line in problems}
    assert named == {"Con:eq_uu_con", "Con:eq_xp_con"}, problems
    assert calls == {
        "#0 solve:base", "#1 solve:check", "#2 solve:shock", "#3 final",
    }, problems  # fmt: skip
