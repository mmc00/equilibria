"""shock() of the manage door: a Shock checked against the run and the closure
before any build (no solve)."""

from __future__ import annotations

import pytest

from equilibria.manage._shock import shock
from equilibria.templates.manage.closure import ManageClosureConfig
from equilibria.templates.manage.data import load_manage
from equilibria.templates.manage.shocks import SHOCKS, Change, Shock, cell, cells_over


def test_recorded_shocks_pass_with_their_holding_closure() -> None:
    data = load_manage()
    for s in SHOCKS.values():
        held = ManageClosureConfig.baseline().holding(s, data)
        assert shock(s, data, held) == s.levels(data)


def test_free_cell_without_holding_names_the_fix() -> None:
    data, s = load_manage(), SHOCKS["gov_spending"]
    with pytest.raises(ValueError, match=r"rshrGDP.*holding"):
        shock(s, data, ManageClosureConfig.baseline())


def test_unknown_variable_is_named() -> None:
    s = Shock("x", (Change("tImpp", cell(), scale=0.5),))
    with pytest.raises(ValueError, match="tImpp"):
        shock(s, load_manage(), ManageClosureConfig.baseline())


def test_empty_set_is_named() -> None:
    s = Shock("x", (Change("tImp", cells_over("iImpp"), scale=0.5),))
    with pytest.raises(ValueError, match="tImp"):
        shock(s, load_manage(), ManageClosureConfig.baseline())


def test_steps_below_one_are_rejected() -> None:
    s = Shock("x", (Change("tVatD0", cell(), add=0.02),), steps=0)
    with pytest.raises(ValueError, match="steps"):
        shock(s, load_manage(), ManageClosureConfig.baseline())


def test_public_cell_helpers_are_the_recorded_ones() -> None:
    data = load_manage()
    assert cells_over("iImp")(data) == SHOCKS["tariff_half"].changes[0].cells(data)
    assert cell("c-oil")(data) == (("c-oil",),)


def test_a_name_in_another_case_names_the_spelling() -> None:
    s = Shock("x", (Change("TIMP", cells_over("iImp"), scale=0.8),))
    with pytest.raises(ValueError, match=r"TIMP.*tImp"):
        shock(s, load_manage(), ManageClosureConfig.baseline())


@pytest.mark.parametrize(
    "bad", [("pwmROW", cell("c-oiil")), ("tImp", cell("c-oil", "x"))]
)
def test_a_cell_the_variable_does_not_have_is_named(bad) -> None:  # noqa: ANN001
    var, cells = bad
    s = Shock("x", (Change(var, cells, scale=1.3),))
    data = load_manage()
    with pytest.raises(ValueError, match=rf"not a cell of {var}") as e:
        shock(s, data, ManageClosureConfig.baseline())
    assert "holding" not in str(e.value)
    with pytest.raises(ValueError, match=rf"not a cell of {var}"):
        ManageClosureConfig.baseline().holding(s, data)
