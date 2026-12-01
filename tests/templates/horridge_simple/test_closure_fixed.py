"""SIMPLE's closures in the levels model: which cells the period model fixes.

The expected cells are typed from the cmf's meaning (``swap A = B``: A becomes
exogenous, B endogenous), not built by the code under test."""

from __future__ import annotations

from typing import Any

import pytest

from equilibria.templates.horridge_simple.template import HorridgeSimple

INDS = ("agr", "min", "mnf", "rsd", "srv")


@pytest.fixture(scope="module")
def models() -> dict[str, Any]:
    return {c: HorridgeSimple(closure=c).period_model() for c in ("fixcap", "mobcap")}


def fixed(pm: Any, name: str, *index: str) -> bool:
    comp = pm.find_component(name)
    return bool((comp[index] if index else comp).fixed)


def test_fixcap_fixes_capital_by_industry(models: dict[str, Any]) -> None:
    pm = models["fixcap"]
    for i in INDS:
        assert fixed(pm, "XT", "Capital", i)  # xfac(capital,i) exogenous
        assert not fixed(pm, "FFAC", "Capital", i)  # ffac(capital,i) freed
        assert fixed(pm, "FFAC", "Labor", i)
        assert fixed(pm, "AFAC", "Capital", i) and fixed(pm, "AFAC", "Labor", i)
    assert fixed(pm, "FFAC_I", "Capital") and not fixed(pm, "XFAC_I", "Capital")
    assert fixed(pm, "XFAC_I", "Labor") and not fixed(pm, "FFAC_I", "Labor")
    assert fixed(pm, "PHI")


def test_mobcap_fixes_the_capital_total(models: dict[str, Any]) -> None:
    pm = models["mobcap"]
    for i in INDS:
        assert not fixed(pm, "XT", "Capital", i)
        assert fixed(pm, "FFAC", "Capital", i) and fixed(pm, "FFAC", "Labor", i)
    for f in ("Capital", "Labor"):
        assert fixed(pm, "XFAC_I", f) and not fixed(pm, "FFAC_I", f)
    assert fixed(pm, "PHI")


def test_labor_in_rsd_is_zero_data(models: dict[str, Any]) -> None:
    """FACTOR(Labor, rsd) = 0: its quantity has no row and stays at 0, in both
    closures; its price still has E_pfac's row."""
    for pm in models.values():
        assert fixed(pm, "XT", "Labor", "rsd")
        assert pm.XT["Labor", "rsd"].value == 0
        assert not fixed(pm, "PT", "Labor", "rsd")
        assert not fixed(pm, "XT", "Labor", "srv")
