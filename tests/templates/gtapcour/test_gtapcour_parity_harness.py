"""GTAPCOUR's tolerance, with no solve: the reference fed as ours passes, a
percent cell is judged as a level (``TOL_REL`` of 1 + x/100), and the qiw
exception of the FTA runs is held to its own bound."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from equilibria.templates.gtap6.parity import CellException, cell_income
from equilibria.templates.gtap6.reports import Result
from equilibria.templates.gtapcour.cmf import reference_run
from equilibria.templates.gtapcour.data import load_gtapcour
from equilibria.templates.gtapcour.parity import (
    CELL_EXCEPTIONS,
    STEPS_FTA,
    TOL_REL,
    TOL_WELFARE,
    compare_run,
    read_reference,
)

DS, EXP = "gtapcour_28x3", "ftenfenr"


@pytest.fixture(scope="module")
def data():  # noqa: ANN201
    return load_gtapcour(DS)


@pytest.fixture(scope="module")
def ref() -> dict:
    return read_reference(reference_run(DS, EXP))


def _as_ours(ref: dict) -> Result:
    out = Result()
    for name, (_, x) in ref.items():
        if x.size and x.min() <= -100.0:
            out[name] = ("lin", x.copy())
        else:
            out[name] = ("pct", 100.0 * np.log1p(x / 100.0))
    return out


def _move(ours: Result, ref: dict, name: str, idx: tuple, points: float) -> str:
    """Move ours at ``name[idx]`` by ``points``; return the cell's label."""
    sets, x = ref[name]
    kind, raw = ours[name]
    raw = raw.copy()
    raw[idx] = 100.0 * np.log1p((x[idx] + points) / 100.0)
    ours[name] = (kind, raw)
    return name + "(" + ",".join(sets[k][i] for k, i in enumerate(idx)) + ")"


def test_the_exception_is_qiw_sgp_in_the_five_fta_runs() -> None:
    assert set(CELL_EXCEPTIONS) == {(DS, e, "qiw", "(sgp,MOR)") for e in STEPS_FTA}


def test_reference_as_ours_passes(data, ref) -> None:  # noqa: ANN001
    gaps = compare_run(_as_ours(ref), data, DS, EXP)
    assert gaps.over_tolerance() == []
    assert set(gaps.exceptions) == {"qiw(sgp,MOR)"}
    g, bound = gaps.exceptions["qiw(sgp,MOR)"]
    assert abs(g.value) < 1e-9 and bound == 1.5e-3


def test_a_percent_cell_is_judged_as_a_level(data, ref) -> None:  # noqa: ANN001
    sets, x = ref["qo"]
    idx = tuple(int(i) for i in np.unravel_index(np.argmin(np.abs(x)), x.shape))
    level = 1.0 + x[idx] / 100.0
    inside, past = 0.5 * TOL_REL * 100 * level, 2.0 * TOL_REL * 100 * level
    ours = _as_ours(ref)
    # past gtap6's 1e-4 points, inside the level rule
    _move(ours, ref, "qo", idx, inside)
    assert inside > 1e-4
    assert compare_run(ours, data, DS, EXP).over_tolerance() == []
    label = _move(ours, ref, "qo", idx, past)
    over = compare_run(ours, data, DS, EXP).over_tolerance()
    assert len(over) == 1 and over[0].startswith(label)


def test_a_large_move_passes_on_its_level(data, ref) -> None:  # noqa: ANN001
    sets, x = ref["qxs"]
    idx = tuple(int(i) for i in np.unravel_index(np.argmax(x), x.shape))
    assert x[idx] > 3000  # qxs(sgp,EU,MOR), +3714 %
    ours = _as_ours(ref)
    _move(ours, ref, "qxs", idx, 5e-3)  # 50x gtap6's points, 1.3e-6 of the level
    assert compare_run(ours, data, DS, EXP).over_tolerance() == []


def test_the_exception_past_its_bound(data, ref) -> None:  # noqa: ANN001
    sets, _ = ref["qiw"]
    idx = (list(sets[0]).index("sgp"), list(sets[1]).index("MOR"))
    ours = _as_ours(ref)
    _move(ours, ref, "qiw", idx, 2e-3)
    over = compare_run(ours, data, DS, EXP).over_tolerance()
    assert len(over) == 1 and over[0].startswith("qiw(sgp,MOR) (exception)")


def test_an_exception_on_no_cell_raises(data, ref) -> None:  # noqa: ANN001
    bad: dict[tuple[str | Path, str, str, str], CellException] = {
        (DS, EXP, "qiw", "(zzz,MOR)"): CellException(None, 1.0, "none")
    }
    with pytest.raises(ValueError, match="exceptions on no cell"):
        compare_run(_as_ours(ref), data, DS, EXP, exceptions=bad)


def test_a_welfare_cell_is_judged_by_its_regions_income(data, ref) -> None:  # noqa: ANN001
    sets, x = ref["EV_ALT"]
    income = cell_income(sets, x.shape, data)
    r = list(sets[0]).index("MOR")

    def moved(share: float) -> list[str]:
        ours = _as_ours(ref)
        kind, raw = ours["EV_ALT"]
        raw = raw.copy()
        raw[r] += share * income[r]
        ours["EV_ALT"] = (kind, raw)
        return compare_run(ours, data, DS, EXP).over_tolerance()

    assert moved(0.5 * TOL_WELFARE) == []
    over = moved(2.0 * TOL_WELFARE)
    assert len(over) == 1 and over[0].startswith("EV_ALT(MOR)")
