"""GTAP 6.2's closure class: the two validated closures as named starting points."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from equilibria.contracts import ModelClosureConfig
from equilibria.templates.gtap6.closure import Gtap6ClosureConfig
from equilibria.templates.gtap6.template import Gtap6


def test_starting_points() -> None:
    assert Gtap6ClosureConfig.std().closure == "std"
    assert Gtap6ClosureConfig.unemp().closure == "unemp"
    assert Gtap6ClosureConfig.unemp(label="mine").label == "mine"
    assert isinstance(Gtap6ClosureConfig.std(), ModelClosureConfig)


def test_unknown_closure_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Gtap6ClosureConfig(closure="free")  # type: ignore[arg-type]


def test_template_takes_the_config_or_the_name() -> None:
    assert Gtap6(closure=Gtap6ClosureConfig.unemp()).closure == "unemp"
    assert Gtap6(closure="std").closure == "std"
