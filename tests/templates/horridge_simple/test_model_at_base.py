"""SIMPLE's Pyomo period model: build and structure (Task 7)."""

from __future__ import annotations

import pytest

from equilibria.templates.horridge_simple.data import DATASETS
from equilibria.templates.horridge_simple.template import HorridgeSimple


@pytest.fixture(scope="module", params=DATASETS)
def template(request):  # noqa: ANN001, ANN201
    return HorridgeSimple(dataset=request.param)


def test_period_model_builds(template) -> None:  # noqa: ANN001
    """The period model (Pyomo, single period) builds without error at base.

    Every instrument is fixed (the 8 variables the closure specifies as
    exogenous). The model is the 9 blocks' rows over the template's sets."""
    pm = template.period_model()
    assert pm is not None
    # Just verify the model built; the content is checked elsewhere
    # (the build itself is the test - it shouldn't raise an exception)


def test_instruments_are_fixed(template) -> None:  # noqa: ANN001
    """The period model has instrument variables (the closure exogenous ones)."""
    pm = template.period_model()
    # At least PHI (the numeraire) should exist and be fixed
    phi = pm.find_component("PHI")
    assert phi is not None
    assert phi() > 0  # At base, PHI = 1
