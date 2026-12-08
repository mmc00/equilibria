"""GTAPCOUR on a private GTAP database (change gtapcour-private-data).

comex_gtap's GTAPCOUR runs are GTAP-licensed: they never enter the repo or CI.
``EQUILIBRIA_COMEX_DATA`` points to a local root with one folder per case; a
case folder holds the database (``sets.har``, ``basedata.har``,
``default.prm``), the Command file and ``tmsk.har``, the coarse run's
``sl4dump.har`` and ``updated.har``, and ``fine/`` with the same two files of a
finer run of the same Command file. Without the variable or a file, every test
here skips and names what is missing.

The first case is Turkey's ``pond_a``: comex ran it at Gragg 2-4-6 with 8
subintervals and again with 12 (maintainer, 2026-12-06); the 12-subinterval
run is the reference.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

CASE, CMF = "pond_a", "tur_pond_a.cmf"
# the FTA moves a few nearly empty CRI-TUR routes by up to about x400 (GEMPACK's
# qxs); at 4/8 steps Newton stalls, as the 28x3 FTA runs did at x38 before 16/32
# (maintainer, 2026-12-07: more steps, no predictor)
NEEDED = (CMF, "tmsk.har", "sl4dump.har", "updated.har", "fine/sl4dump.har",
          "fine/updated.har")  # fmt: skip


# The Milk route CRI->TUR, the one cell over the tolerance (maintainer,
# 2026-12-08). Ours is 2.2915591 (VXMD), the same to every printed digit at
# 32/64, Hermite 16 and Hermite 8. GEMPACK's 8- and 12-subinterval runs give
# 2.2912676 and 2.2915249: it moves toward ours, and extrapolated at order 4
# or 6 its limit is 2.291588 or 2.291550, around ours. The bound is the
# order-4 limit's distance from the 12-subinterval run: 1.1 points of qxs,
# 2.8e-5 relative on the value headers.
_MILK_PCT = ("qxs", "p_VXMD_L")
_MILK_VALUES = ("VIWS", "VXWD", "VXMD")
_MILK_WHY = "GEMPACK's subinterval error: 8 -> 12 moves toward ours"


def private_exceptions(case: Path) -> dict[tuple[str | Path, str, str, str], Any]:
    """The pond_a cells held to a bound of their own, keyed as
    ``compare_run`` reads them."""
    from equilibria.templates.gtap6.parity import CellException

    pct = CellException(reference=None, bound=1.1, why=_MILK_WHY)
    rel = CellException(reference=None, bound=2.8e-5, why=_MILK_WHY)
    out: dict[tuple[str | Path, str, str, str], Any] = {
        (case, CASE, v, "(Milk,CRI,TUR)"): pct for v in _MILK_PCT
    }
    out.update({(case, CASE, h, "(4, 8, 34)"): rel for h in _MILK_VALUES})
    return out


def missing(root: str | None, case: str = CASE) -> str | None:
    """Why the private case cannot run, or None when it can."""
    if not root:
        return "EQUILIBRIA_COMEX_DATA is not set"
    folder = Path(root).expanduser() / case
    if not folder.is_dir():
        return f"no private case folder {case}"
    for name in NEEDED:
        if not (folder / name).is_file():
            return f"{case}: no {name}"
    return None


def test_skip_reason_names_the_case(tmp_path: Path) -> None:
    assert missing(None) == "EQUILIBRIA_COMEX_DATA is not set"
    assert missing(str(tmp_path)) == f"no private case folder {CASE}"
    (tmp_path / CASE).mkdir()
    assert missing(str(tmp_path)) == f"{CASE}: no {CMF}"


@pytest.fixture(scope="module")
def case() -> Path:
    pytest.importorskip("jax")
    root = os.environ.get("EQUILIBRIA_COMEX_DATA")
    reason = missing(root)
    if reason:
        pytest.skip(reason)
    return Path(str(root)).expanduser() / CASE


@pytest.mark.private
@pytest.mark.slow
def test_private_check_returns_the_base(case: Path) -> None:
    """Rung 2 on the private database: ``check`` (no shock) solves and is
    ``base`` within gtap6's ``CHECK_BOUND``."""
    from equilibria.core.driver import fly_period
    from equilibria.templates.gtap6.recipe import newton_family_relative
    from equilibria.templates.gtapcour.cmf import read_cmf_run
    from equilibria.templates.gtapcour.data import load_gtapcour
    from equilibria.templates.gtapcour.template import Gtapcour, gtapcour_path
    from tests.family.test_gtap6_family import CHECK_BOUND

    run = read_cmf_run(case / CMF, load_gtapcour(case))
    template = Gtapcour(dataset=case, closure=run.exogenous, backend="family")
    recipe = gtapcour_path(steps=1, solver=newton_family_relative())
    m = template.build(("base", "check"))
    for period in ("base", "check"):
        out = fly_period(m, recipe, period, template=template)
    assert out["code"] == "optimal"
    worst = max(
        abs(m.value(n, i, "check") - m.value(n, i, "base"))
        / max(abs(m.value(n, i, "base")), 1.0)
        for n, i in m.cells("base")
    )
    assert worst <= CHECK_BOUND


@pytest.mark.private
@pytest.mark.slow
def test_private_matches_the_fine_run(case: Path) -> None:
    """Every compared cell against the fine run at the parity tolerance, the
    Milk route at its own bound (``private_exceptions``)."""
    from equilibria.templates.gtapcour.cmf import read_cmf_run
    from equilibria.templates.gtapcour.data import load_gtapcour
    from equilibria.templates.gtapcour.parity import compare_run, hermite_run

    data = load_gtapcour(case)
    run = read_cmf_run(case / CMF, data)
    ours, values, ends = hermite_run(case, CASE, run=run)
    gaps: Any = compare_run(ours, data, case, CASE, values, ends,
                            exceptions=private_exceptions(case),
                            reference=case / "fine")  # fmt: skip
    over = gaps.over_tolerance()
    assert not over, "\n".join(over)
