"""A closure read from a Command file, with its swaps (change
gtapcour-private-data): comex_gtap's runs swap employment for the real wage,
so their closure is none of the six names."""

from __future__ import annotations

from pathlib import Path

import pytest

from equilibria.templates.gtapcour.cmf import (
    expected_cells,
    gemsim_run,
    read_cmf_run,
)
from equilibria.templates.gtapcour.data import load_gtapcour
from equilibria.templates.gtapcour.template import Gtapcour

DS = "gtapcour_28x3"
SWAP = 'swap qo("UnSkLab","MOR") = pfactreal("UnSkLab","MOR");\n'


def test_swap_gives_enuntr(tmp_path: Path) -> None:
    data = load_gtapcour(DS)
    path = tmp_path / "run.cmf"
    path.write_text((gemsim_run(DS, "mlenfetr") / "run.cmf").read_text() + SWAP)
    run = read_cmf_run(path, data)
    assert run.exogenous == expected_cells("enuntr", data)
    assert run.closure == "enuntr"


def test_cmf_closure_square_on_pyomo() -> None:
    cells = expected_cells("enfenr", load_gtapcour(DS))
    Gtapcour(closure=cells).period_model()


def test_cmf_closure_not_square_raises() -> None:
    cells = expected_cells("enfenr", load_gtapcour(DS)) - {("qo", ("UnSkLab", "MOR"))}
    with pytest.raises(ValueError, match="command-file closure.*free"):
        Gtapcour(closure=cells).period_model()
