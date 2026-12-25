"""``equilibria.gtap.replicate``: run a recorded GEMSIM run and compare every cell."""

from __future__ import annotations

import pytest

from equilibria.gtap._replicate import replicate


@pytest.mark.integration
@pytest.mark.parametrize("exp", ["tbl46a", "tbl65b"])
def test_replicate(exp: str) -> None:
    r = replicate("nus333", exp)
    # every mapped cell of nus333: the 414 of the book's runs (tests/compare/_oracle.py
    # EX18_TOTAL) plus the variables only sltoht's levels carry
    assert r.report.overall["cells"] == 454
    # With unit elasticities at 1.01, tbl65b left out qgd, qgm and qst (0.17 %).
    assert r.over_tolerance() == []


def test_replicate_unknown_run() -> None:
    with pytest.raises(FileNotFoundError, match="tbl46a"):
        replicate("nus333", "tbl99")


def test_replicate_unknown_dataset() -> None:
    with pytest.raises(FileNotFoundError, match="no_such_dataset"):
        replicate("no_such_dataset", "tbl46a")
