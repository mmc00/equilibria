"""GTAP 6.2's closure class: the two validated closures as named starting points."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from equilibria.contracts import ModelClosureConfig
from equilibria.templates.gtap6.closure import GTAP6ClosureConfig
from equilibria.templates.gtap6.template import GTAP6


def test_starting_points() -> None:
    assert GTAP6ClosureConfig.std().closure == "std"
    assert GTAP6ClosureConfig.unemp().closure == "unemp"
    assert GTAP6ClosureConfig.unemp(label="mine").label == "mine"
    assert isinstance(GTAP6ClosureConfig.std(), ModelClosureConfig)


def test_unknown_closure_is_rejected() -> None:
    with pytest.raises(ValidationError):
        GTAP6ClosureConfig(closure="free")  # ty: ignore[invalid-argument-type]


def test_template_takes_the_config_or_the_name() -> None:
    assert GTAP6(closure=GTAP6ClosureConfig.unemp()).closure == "unemp"
    assert GTAP6(closure="std").closure == "std"


@pytest.mark.parametrize(
    "change",
    [
        {"capital_mobility": "sluggish"},
        {"numeraire": "pgdp"},
        {"fixed": ("qo",)},
        {"endogenous": ("pfactwld",)},
        {"numeraire_mode": "free"},
    ],
)
def test_a_field_the_template_would_ignore_is_rejected(change) -> None:  # noqa: ANN001
    """Only ``closure`` reaches the model: a change to any other closure field
    would be dropped in silence, so it is an error that says where to go."""
    with pytest.raises(ValidationError, match="overwrite"):
        GTAP6ClosureConfig.std(**change)
