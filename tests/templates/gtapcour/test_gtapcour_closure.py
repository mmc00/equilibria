"""GTAPCOUR's closure class: the six validated closures as named starting points."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from equilibria.contracts import ModelClosureConfig
from equilibria.templates.gtapcour.closure import GtapcourClosureConfig
from equilibria.templates.gtapcour.cmf import CLOSURES
from equilibria.templates.gtapcour.template import Gtapcour


@pytest.mark.parametrize("closure", CLOSURES)
def test_one_starting_point_per_closure(closure: str) -> None:
    config = getattr(GtapcourClosureConfig, closure)()
    assert config.closure == closure and config.name == closure
    assert isinstance(config, ModelClosureConfig)
    assert Gtapcour(closure=config).closure == closure


def test_the_default_is_the_templates() -> None:
    assert GtapcourClosureConfig().closure == Gtapcour().closure == "enfenr"


def test_unknown_closure_is_rejected() -> None:
    with pytest.raises(ValidationError):
        GtapcourClosureConfig(closure="std")  # ty: ignore[invalid-argument-type]


def test_a_field_the_template_would_ignore_is_rejected() -> None:
    with pytest.raises(ValidationError, match="overwrite"):
        GtapcourClosureConfig.nefetr(numeraire="pgdp")
