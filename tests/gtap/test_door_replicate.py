"""``equilibria.gtap.replicate``: run a recorded GEMSIM run and compare every cell."""

from __future__ import annotations

import pytest

from equilibria.gtap._replicate import replicate

# TBL65B: three cells between 0.167 % and 0.171 % of GEMSIM, the same three and the same
# numbers as the @overwrite notebook's golden (tests/examples/golden/pr3c_outputs_main.json):
# equilibria deflates the real wage with a one-step Tornqvist, GEMPACK with its Divisia
# ppriv (tests/templates/gtap/test_nus333_tbl65b_unemployment.py).
KNOWN = {
    "tbl46a": [],
    "tbl65b": [
        "qgd('USA', 'MFG') post",
        "qgm('USA', 'MFG') post",
        "qst('USA', 'SER') post",
    ],
}


@pytest.mark.integration
@pytest.mark.parametrize("exp", sorted(KNOWN))
def test_replicate(exp: str) -> None:
    r = replicate("nus333", exp)
    # every mapped cell of nus333: the 414 of the book's runs (tests/compare/_oracle.py
    # EX18_TOTAL) plus the variables only sltoht's levels carry
    assert r.report.overall["cells"] == 454
    assert [x.split(":")[0] for x in r.over_tolerance()] == KNOWN[exp]
    assert all(abs(c.a / c.b - 1) < 0.002 for c in r.report.cells if not c.passed)


def test_replicate_unknown_run() -> None:
    with pytest.raises(FileNotFoundError, match="tbl46a"):
        replicate("nus333", "tbl99")


def test_replicate_unknown_dataset() -> None:
    with pytest.raises(FileNotFoundError, match="no_such_dataset"):
        replicate("no_such_dataset", "tbl46a")
