"""The shared cmf reader: ``swap A = B`` exchanges an exogenous and an
endogenous cell in either order, as GEMPACK does (``swap qo(...) = pfactreal(...)`` with
``qo`` the exogenous side reads as the other order)."""

from __future__ import annotations

from pathlib import Path

import pytest

from equilibria.babel.gempack.cmf import read_cmf

SETS = {"REG": ("a", "b"), "ENDW_COMM": ("lab",)}
DOMAINS = {"qo": ("ENDW_COMM", "REG"), "pfactreal": ("ENDW_COMM", "REG")}


def _exogenous(tmp_path: Path, swap: str) -> frozenset:
    path = tmp_path / "run.cmf"
    path.write_text(f"Exogenous qo;\n{swap}\n")
    return read_cmf(path, SETS, DOMAINS).exogenous


@pytest.mark.parametrize(
    "swap",
    [
        'swap pfactreal("lab","a") = qo("lab","a");',
        'swap qo("lab","a") = pfactreal("lab","a");',
    ],
)
def test_swap_either_order(tmp_path: Path, swap: str) -> None:
    assert _exogenous(tmp_path, swap) == {
        ("pfactreal", ("lab", "a")),
        ("qo", ("lab", "b")),
    }


def test_swap_two_exogenous_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="both"):
        _exogenous(tmp_path, 'swap qo("lab","a") = qo("lab","b");')
