"""MANAGE's 2015 start point: what ``advance_year`` fixes and what
``start_from_last_year`` and ``unread_from_last_year`` set, against GAMS (no
solve).

``MANAGE``'s recipe runs ``freeze_other_periods``, ``advance_year``,
``start_from_last_year`` and ``unread_from_last_year`` before the 2015 solve.
Here the steps run and the solve does not. The exogenous 2015 cells must be GAMS's fixed cells of 2015
(``GHA_BaU.gdx``), the free cells GAMS's start point (``gha2015_scalar.gms``,
written by the recorded run at the start of its solve), and every 2015 row,
divided as GAMS divides it, must equal GAMS's own row there.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from tests.templates.manage._helpers import (
    SOLUTION_FLOOR,
    convert_rows,
    gams_cell,
    row_divisor,
    stepped,
)

from equilibria.templates.manage.calibration import (
    DEBT_HISTORY,
    SOLVE_YEAR_FIXED,
    gams_key,
)
from equilibria.templates.manage.convert import levels_by_family, read_dict, read_levels
from equilibria.templates.manage.data import gams_levels
from equilibria.templates.manage.residuals import block_residuals
from equilibria.templates.manage.template import MANAGE

GMS = "gha2015_scalar.gms"
YEAR = "2015"
REL = 1e-12  # the exogenous and start values are copies or one product: rounding


@pytest.fixture(scope="module")
def template(bau_path: Path) -> MANAGE:
    return MANAGE(bau_path=bau_path)


@pytest.fixture(scope="module")
def model(template):  # noqa: ANN001, ANN201
    return stepped(template)


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=REL, abs_tol=0.0)


def test_exogenous_2015_matches_gams(model, template) -> None:  # noqa: ANN001
    """Every cell fixed in 2015 is GAMS's fixed cell of 2015, value and both
    bounds; a lag ``<var>_lag`` is last year's level of ``<var>``; a cell with
    no GDX record is at GAMS's default level 0; ``lambdaxfac`` off its rows is
    at its 2015 level (the GDX has none of its bounds, ``data.py``); any other
    cell GAMS does not fix is one no row reads (``MANAGE`` pins it)."""
    fixed = {k.lower(): v for k, v in template.data().closure_cells.items()}
    # lambdaxfac's fixed cells are not in the GDX's bounds (kill_equ.inc resets
    # both): their 2015 level is the value GAMS held them at
    levels = {k.lower(): v for k, v in gams_levels(template.bau_path, YEAR).items()}
    unread = template.unread_cells()
    wrong, unknown, checked = [], [], 0
    for name in model.var_names():
        bounds = model.bounds(name, YEAR)
        for key in model.fixed_cells(name, YEAR):
            got = model.value(name, key, YEAR)
            lo, up = bounds[key]
            if lo != got or up != got:
                wrong.append((name, key, "bounds", lo, up, got))
            if name.endswith("_lag"):
                want = model.value(name.removesuffix("_lag"), key, "2014")
            elif (name, key) in unread:
                continue
            elif name in DEBT_HISTORY:  # nothing was issued before the base year
                want = 0.0
            elif name in SOLVE_YEAR_FIXED:  # not a compared family (no 2014 level)
                want = levels[name.lower()].get(key, 0.0)
            else:
                gkey = gams_cell(name, key)
                cells = fixed.get(name.lower(), {})
                level = levels.get(name.lower(), {})
                if gkey in cells:
                    want = cells[gkey]
                elif gkey not in level:  # no GAMS record: GAMS's default level
                    want = 0.0
                elif name == "lambdaxfac":  # both bounds killed: its level
                    want = level[gkey]
                else:
                    unknown.append((name, key))
                    continue
            checked += 1
            if not _close(got, want):
                wrong.append((name, key, got, want))
    assert checked > 3000
    assert unknown == [], unknown[:10]
    assert wrong == [], wrong[:10]


def test_exogenous_drivers(model) -> None:  # noqa: ANN001
    """The design's table: the GDP target, labour supply, transfers from abroad."""
    assert model.value("rgdpmp", (), YEAR) == pytest.approx(102178.21, rel=1e-12)
    growth = model.value("atFmSup", ("f-clerks", "sumInst"), YEAR) / model.value(
        "atFmSup", ("f-clerks", "sumInst"), "2014"
    )
    assert growth == pytest.approx(1.0256789638305106, rel=1e-12)
    assert model.is_fixed("savfGDP", (), YEAR) and model.is_fixed("er", (), YEAR)
    assert not model.is_fixed("chixFacL", (), YEAR)


def test_every_gams_fixed_cell_is_fixed(model, template) -> None:  # noqa: ANN001
    """No cell GAMS holds fixed in 2015 is free in Python."""
    fixed = {k.lower(): v for k, v in template.data().closure_cells.items()}
    free = []
    for name in model.var_names():
        cells = fixed.get(name.lower(), {})
        held = model.fixed_cells(name, YEAR)
        for key in model.var_cells(name, YEAR):
            if key not in held and gams_cell(name, key) in cells:
                free.append((name, key))
    assert free == [], free[:10]


def _start(run_dir: Path) -> dict[str, dict[tuple[str, ...], float]]:
    names = read_dict(run_dir / "gha2015_dict.txt")
    by_family = levels_by_family(names, read_levels(run_dir / GMS))
    return {k.lower(): v for k, v in by_family.items()}


def test_start_point_matches_convert(model, run_dir: Path) -> None:  # noqa: ANN001
    """Every free 2015 cell starts at GAMS's start (``gha2015_scalar.gms``),
    the reporting columns included, and the upstream quirks with them:
    ``tPaf`` of the goods GHA does not export starts at 0
    (``resLastYear.inc:393`` copies only ``iExp``), and so does
    ``nshrGDP(h-hhold)`` (``:275`` copies ``nshrGDP`` only over ``f``)."""
    start = _start(run_dir)
    wrong, missing, checked = [], [], 0
    for name in model.var_names():
        held = model.fixed_cells(name, YEAR)
        for key in model.var_cells(name, YEAR):
            if key in held:
                continue
            cells = start.get(name.lower())
            gkey = gams_cell(name, key)
            if cells is None or gkey not in cells:
                missing.append((name, key))
                continue
            checked += 1
            got = model.value(name, key, YEAR)
            if not _close(got, cells[gkey]):
                wrong.append((name, key, got, cells[gkey]))
    assert missing == [], missing[:10]
    assert checked == 9452
    assert wrong == [], wrong[:10]
    assert model.value("tPaf", ("c-coa", "a-i_s"), YEAR) == 0.0
    assert not model.is_fixed("nshrGDP", ("h-hhold",), YEAR)
    assert model.value("nshrGDP", ("h-hhold",), "2014") > 0.5
    assert model.value("nshrGDP", ("h-hhold",), YEAR) == 0.0
    for f in ("g-govt", "i-CGDS"):  # over f: last year's level
        assert model.value("nshrGDP", (f,), YEAR) == model.value(
            "nshrGDP", (f,), "2014"
        )


def test_start_rows_are_gams_rows(model, template, run_dir: Path) -> None:  # noqa: ANN001
    """At the start point every 2015 row, divided as GAMS divides it, equals
    GAMS's own row (the residuals of ``gha2015_scalar.gms``, as large as 2.33
    in ``e_paf(c-coa,a-i_s)``)."""
    data = template.data()
    families = template.families()
    ours = block_residuals(model.pyomo, families, period=YEAR)
    theirs = convert_rows(run_dir, GMS, families)
    gap: dict[str, float] = {}
    for fam, rows in ours.items():
        for key, r in rows.items():
            plain = () if key == (None,) else tuple(str(k) for k in key)
            gkey = gams_key(fam, plain)
            div = row_divisor(fam, gkey, data.base, data.params, data.sets)
            g = abs(r / div - theirs[(fam, gkey)])
            gap[fam] = max(gap.get(fam, 0.0), g)
    assert max(abs(r) for r in theirs.values()) > 1.0  # far from the solution
    bad = {f: g for f, g in gap.items() if g > SOLUTION_FLOOR}
    assert bad == {}, bad


# GAMS leaves these free and no row reads them, so GHA_BaU.gdx reports them at
# the level resLastYear.inc gives them (steps.unread_from_last_year)
UNREAD = {
    ("totTr", ("w-ww_world",)): 4974.5918641306425,  # value growth, :128
    ("ps", ("c-coa",)): 0.17329658250446553,  # iniEmis.inc:640, ps on iAct only
    ("ps", ("c-gas",)): 0.3617170875051258,
    ("ps", ("c-gdt",)): 0.3503459708520223,
}


def test_unread_cells_are_gams_levels(model, template) -> None:  # noqa: ANN001
    """Every cell no row reads is at GHA_BaU.gdx's 2015 level (0 where the GDX
    has no record), fixed at it; the four that differ from 2014 included."""
    levels = {k.lower(): v for k, v in gams_levels(template.bau_path, YEAR).items()}
    wrong = []
    for name, key in template.unread_cells():
        want = levels.get(name.lower(), {}).get(gams_cell(name, key), 0.0)
        got = model.value(name, key, YEAR)
        if not _close(got, want) and not (got == want == 0.0):
            wrong.append((name, key, got, want))
        assert model.is_fixed(name, key, YEAR), (name, key)
    assert wrong == [], wrong[:10]
    for (name, key), want in UNREAD.items():
        assert (name, key) in template.unread_cells()
        assert model.value(name, key, YEAR) == pytest.approx(want, rel=REL)


def test_mutant_without_unread_from_last_year(template) -> None:  # noqa: ANN001
    """Without the step the four cells keep their 2014 level, not GAMS's."""
    from dataclasses import replace

    from equilibria.core.recipe import KindPlan
    from equilibria.templates.manage.steps import unread_from_last_year

    recipe = template.default_recipe()
    plan = recipe.plans["step"]
    before = tuple(s for s in plan.before if s is not unread_from_last_year)
    assert len(before) == len(plan.before) - 1
    mutant = replace(
        recipe,
        plans={**recipe.plans, "step": KindPlan(before=before, solver=plan.solver)},
    )
    model = stepped(template, mutant)
    for (name, key), want in UNREAD.items():
        assert not _close(model.value(name, key, YEAR), want), (name, key)
