"""release_check.py: a tool refuses to record a run made by another GEMPACK release.

gtapv7.exe/gtapuv7.exe (RunGTAP) print 12.1.003; tablo/gemsim/sltoht of the GEMPACK
install print 11.3.004. Each record's tool_version is the release of the program that made it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from equilibria.sources import GEMPACK_MODEL_DIR

sys.path.insert(0, str(GEMPACK_MODEL_DIR / "tools"))
import release_check  # noqa: E402  # ty: ignore[import-not-found]

# the banners of a GTAP 11 matrix record's consoles (gtapv7.exe, GEMPACK's sltoht);
# the GTAP 10A records are dumped by RunGTAP's sltohta, whose banner is 10.0-002
SOLVE = " <GEMPACK Release 12.1.003   January 2020>\n"
SLTOHT = " <GEMPACK Release 11.3.004   January 2015>\n"


def _consoles(tmp_path: Path) -> tuple[Path, Path]:
    solve, sltoht = tmp_path / "solve_console.txt", tmp_path / "sltoht_console.txt"
    solve.write_text("GTAPV7\n" + SOLVE)
    sltoht.write_text(
        "SLTOHT\n" + SLTOHT + "  !    <GEMPACK Release 12.1.003   January 2020>\n"
    )
    return solve, sltoht


def test_release_parses_both_banners(tmp_path: Path) -> None:
    solve, sltoht = _consoles(tmp_path)
    assert release_check.release(solve) == "12.1.003"
    assert (
        release_check.release(sltoht) == "11.3.004"
    )  # the first banner, not the .sl4's


def test_release_mismatch_refuses(tmp_path: Path) -> None:
    solve, sltoht = _consoles(tmp_path)
    with pytest.raises(release_check.ReleaseMismatch, match=r"11\.3\.004.*12\.1\.003"):
        release_check.require(sltoht, "12.1.003")
    assert release_check.require(solve, "12.1.003") == "12.1.003"


def test_console_without_banner_refuses(tmp_path: Path) -> None:
    console = tmp_path / "console.txt"
    console.write_text("no banner here\n")
    with pytest.raises(release_check.ReleaseMismatch, match="no GEMPACK Release"):
        release_check.require(console, "11.3.004")
