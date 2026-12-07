"""The shared cmf reader: a shock whose values come from a HAR header
(``shock tms = file tmsk.har header "tmsk";``), as comex_gtap's GTAPCOUR runs
write it, with an absolute Windows path that the Mac must resolve next to the
Command file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from equilibria.babel.gempack.cmf import read_cmf
from equilibria.babel.har.symbols import HeaderArray
from equilibria.babel.har.writer import write_har

SETS = {"REG": ("a", "b"), "TRAD_COMM": ("x",)}
DOMAINS = {"tms": ("TRAD_COMM", "REG", "REG"), "pop": ("REG",)}
VALUES = np.array([[[-1.5, -2.0], [-3.25, 0.0]]])


def _har(tmp_path: Path, array: np.ndarray, sets: list[str]) -> None:
    elements = [list(SETS[s]) for s in sets]
    write_har(
        tmp_path / "tmsk.har",
        {
            "TMSK": HeaderArray(
                "TMSK", "tmsk", "import tariff shock", array, sets, elements
            )
        },
    )


def _run(tmp_path: Path, text: str):  # noqa: ANN202
    path = tmp_path / "run.cmf"
    path.write_text(text)
    return read_cmf(path, SETS, DOMAINS)


def test_shock_from_file(tmp_path: Path) -> None:
    _har(tmp_path, VALUES, ["TRAD_COMM", "REG", "REG"])
    run = _run(
        tmp_path, 'Exogenous tms pop;\nshock tms = file tmsk.har header "TMSK";\n'
    )
    assert run.shocks["tms"] == {
        ("x", "a", "a"): -1.5,
        ("x", "a", "b"): -2.0,
        ("x", "b", "a"): -3.25,
        ("x", "b", "b"): 0.0,
    }


def test_shock_file_windows_path_falls_back(tmp_path: Path) -> None:
    _har(tmp_path, VALUES, ["TRAD_COMM", "REG", "REG"])
    run = _run(
        tmp_path,
        'Exogenous tms pop;\nshock tms = file C:\\runs\\tur\\tmsk.har header "tmsk";\n',
    )
    assert run.shocks["tms"][("x", "b", "a")] == -3.25


def test_shock_file_shape_mismatch_raises(tmp_path: Path) -> None:
    _har(tmp_path, VALUES[:, 0, :], ["TRAD_COMM", "REG"])
    with pytest.raises(ValueError, match=r"TMSK.*\(1, 2\)"):
        _run(tmp_path, 'Exogenous tms pop;\nshock tms = file tmsk.har header "TMSK";\n')


def test_shock_file_endogenous_raises(tmp_path: Path) -> None:
    _har(tmp_path, VALUES, ["TRAD_COMM", "REG", "REG"])
    with pytest.raises(ValueError, match="is endogenous"):
        _run(tmp_path, 'Exogenous pop;\nshock tms = file tmsk.har header "TMSK";\n')
