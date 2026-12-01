"""SIMPLE closures: test that fixed variables match cmf exogenous for fixcap/mobcap."""

from __future__ import annotations

import pyomo.environ as pyo
import pytest

from equilibria.templates.horridge_simple.template import HorridgeSimple


@pytest.fixture(params=["fixcap", "mobcap"])
def closure(request):  # noqa: ANN001, ANN201
    """Test both closures."""
    return request.param


def test_fixed_set_matches_closure(closure) -> None:  # noqa: ANN001
    """The period model fixes the right variables for each closure.

    - fixcap: capital quantity is fixed per sector (xfac_i, ffac_i exogenous)
    - mobcap: capital can move between sectors (only xfac_i exogenous)
    """
    dataset = "horridge_simple"
    template = HorridgeSimple(dataset=dataset)

    # Determine which variables should be fixed for this closure
    if closure == "fixcap":
        # In fixcap: capital is fixed, so both xfac_i and ffac_i are exogenous
        exogenous_list = [
            "afac",
            "ffac",
            "fqexp",
            "ftot",
            "pfimp",
            "phi",
            "xfac_i",
            "ffac_i",
        ]
    else:  # mobcap
        # In mobcap: capital can move, so only xfac_i is exogenous
        exogenous_list = ["afac", "ffac", "fqexp", "ftot", "pfimp", "phi", "xfac_i"]

    # Build the period model with the closure's exogenous list
    pm = template.period_model(exogenous=exogenous_list)

    # Verify exactly these variables (uppercase for Pyomo) are fixed
    fixed_vars = {
        name
        for name in pm.component_map(pyo.Var)
        if pm.find_component(name) is not None and pm.find_component(name).is_fixed()
    }

    expected_fixed = {e.upper() for e in exogenous_list}
    assert fixed_vars == expected_fixed, (
        f"Closure {closure}: fixed vars {fixed_vars} != expected {expected_fixed}"
    )
