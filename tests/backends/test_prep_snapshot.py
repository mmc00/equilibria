"""The prep snapshot (MAR-218): the hash of every Pyomo component before each solve
and at the end of a run with no solver, for any Pyomo template."""

from __future__ import annotations

import sys
from typing import Any

import pytest
from tests.templates.gtap import _period_snapshot as snap

from equilibria.backends import prep_snapshot as ps
from equilibria.templates.gtap.prep_snapshot_seam import gtap_fake_seam
from equilibria.templates.simple_open import SimpleOpenEconomy

TARIFF_ABOLITION = {"tau_m": 0.0}


def _gtap_case(case: str) -> tuple[Any, Any, Any]:
    return snap.case_run(case)


def test_gtap_case_equals_the_saved_snapshot(monkeypatch) -> None:
    snap.quiet_caches(monkeypatch)
    template, recipe, shock = _gtap_case("gtap_ifsub1")
    got = ps.take(template, recipe, shock=shock, seam=gtap_fake_seam())
    assert ps.diff(snap.load_fixture()["gtap_ifsub1"], got) == []


def test_gtap_seam_covers_the_settle(monkeypatch) -> None:
    snap.quiet_caches(monkeypatch)
    monkeypatch.setitem(sys.modules, "path_capi_python", None)  # no PATH at all
    template, recipe, shock = _gtap_case("gtap_f35")
    got = ps.take(template, recipe, shock=shock, seam=gtap_fake_seam())
    assert [s["call"] for s in got] == [
        s["call"] for s in snap.load_fixture()["gtap_f35"]
    ]


def test_fake_solver_recipe_records_success() -> None:
    template = SimpleOpenEconomy()
    recipe = ps.fake_solver_recipe(template.default_recipe())
    from equilibria.core import Exercise

    codes = Exercise(template, recipe, shock=TARIFF_ABOLITION).run()
    solved = [p for p, c in codes.items() if c["code"] != "not solved"]
    assert solved and all(codes[p]["code"] == "optimal" for p in solved)


def test_snapshot_of_a_template_with_no_seam_names_its_periods() -> None:
    template = SimpleOpenEconomy()
    got = ps.take(template, template.default_recipe(), shock=TARIFF_ABOLITION)
    assert [s["call"] for s in got] == [
        "solve:base", "solve:check", "solve:shock", "final",
    ]  # fmt: skip
    assert all(s["components"] for s in got)


def test_diff_names_the_changed_component() -> None:
    a = [{"call": "solve:base", "components": {"Var:x": "1", "Param:p": "2"}}]
    b = [{"call": "solve:base", "components": {"Var:x": "1", "Param:p": "3"}}]
    assert ps.diff(a, b) == ["#0 solve:base: Param:p"]
