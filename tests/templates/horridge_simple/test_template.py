"""SIMPLE's ModelTemplate: creates the blocks model at base."""

from __future__ import annotations

import pytest

from equilibria.templates.horridge_simple.data import DATASETS
from equilibria.templates.horridge_simple.template import HorridgeSimple


@pytest.fixture(scope="module", params=DATASETS)
def template(request):  # noqa: ANN001, ANN201
    return HorridgeSimple(dataset=request.param)


def test_template_loads(template) -> None:  # noqa: ANN001
    """The template loads and can generate a string representation."""
    r = repr(template)
    assert "HorridgeSimple" in r
    assert "commodities" in r


def test_create_model_builds(template) -> None:  # noqa: ANN001
    """create_model builds without error and has the expected sets."""
    model = template.create_model()
    assert model.name == template.name
    set_names = set(model.set_manager)
    expected_sets = {"COM", "IND", "FAC", "LOCFIN", "LOCUSR", "SRC", "CS", "NODE"}
    assert expected_sets <= set_names


def test_model_has_blocks(template) -> None:  # noqa: ANN001
    """The model has all expected blocks."""
    model = template.create_model()
    block_names = {b.name for b in model.blocks}
    expected_blocks = {
        "CESTree",
        "SourcePrices",
        "ExportDemand",
        "GoodsMarkets",
        "FactorMarkets",
        "Absorption",
        "NationalAccounts",
        "AgentPrices",
        "NumeraireExchangeRate",
    }
    assert expected_blocks == block_names


def test_calibration_matches_model_sets(template) -> None:  # noqa: ANN001
    """The calibration sets match what the model expects."""
    cal = template.calibration()
    model = template.create_model(calibration=cal)
    sets_in_model = {
        name: set(model.set_manager.get(name).elements)
        for name in ["COM", "IND", "FAC", "LOCFIN", "LOCUSR", "CS", "NODE"]
    }
    for name in ["COM", "IND", "FAC", "LOCFIN", "LOCUSR", "CS", "NODE"]:
        assert sets_in_model[name] == set(cal.sets[name])
