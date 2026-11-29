"""MANAGE's 2015 solve against GAMS: run twice, and measured family by family.

Both tests solve the assembled 8,843-row system with IPOPT. The Task 9
dispatch stopped before the first full solve (the maintainer decides whether
it runs on the Mac, from the measured build and the solve estimate), so they
are skipped until then. ``test_gams_parity_measure`` asserts only that the
solve converged and that Walras's law holds; it writes the largest absolute
and relative difference of each family against nlpec-ipopt (``GHA_BaU.gdx``)
and against PATH (``out.gdx``, through the CONVERT dictionary) to
``_measured.txt`` for the maintainer, who sets the tolerance (design, "Tolerance
policy"). No tolerance is chosen here.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from equilibria.core.exercise import Exercise
from equilibria.sources import reference
from equilibria.templates.manage.calibration import VARIABLES
from equilibria.templates.manage.data import gams_levels
from equilibria.templates.manage.template import ManageTemplate

STOPPED = (
    "STOPPED BEFORE SOLVE: the 2015 IPOPT solve has not been run yet; the "
    "maintainer decides from the Task 9 solve estimate"
)
YEAR = "2015"
MEASURED = Path(__file__).with_name("_measured.txt")


def _vector(model) -> dict[tuple[str, tuple], float]:  # noqa: ANN001
    return {
        (name, key): model.value(name, key, YEAR)
        for name in model.var_names()
        for key in model.var_cells(name, YEAR)
    }


def _no_vintage(name: str, key: tuple[str, ...]) -> tuple[str, ...]:
    dom = next((d for v, d in VARIABLES.items() if v.lower() == name.lower()), None)
    if dom is None or len(dom) != len(key):
        return key
    return tuple(e for d, e in zip(dom, key, strict=True) if d != "v")


def _path_levels(dict_path: Path) -> dict[str, dict[tuple[str, ...], float]]:
    """PATH's 2015 solution (``out.gdx``: ``x1..xN`` of the CONVERT model),
    named by the dictionary."""
    from equilibria.babel.gdx.reader import read_gdx, read_variable_values
    from equilibria.templates.manage.convert import read_dict

    run = reference(
        "gha_gtap9", "gams", form="mcp", task="baseline", year=2015,
        mcp_solver="path",
    )  # fmt: skip
    names = read_dict(dict_path)
    gdx = read_gdx(run / "out.gdx")
    out: dict[str, dict[tuple[str, ...], float]] = {}
    for j, (fam, idx) in enumerate(names.cols, start=1):
        rec = read_variable_values(gdx, f"x{j}")
        level = next(iter(rec.values()))["level"] if rec else 0.0
        out.setdefault(fam.lower(), {})[_no_vintage(fam, idx[:-1])] = level
    return out


def _measure(
    model,  # noqa: ANN001
    ref: dict[str, dict[tuple, float]],
    year: str = YEAR,
) -> dict[str, tuple]:
    """``{variable: (largest abs, largest rel difference)}`` in ``year`` over
    the cells both sides have (``ref`` keyed as the GDX keys them)."""
    by_name = {
        k.lower(): {_no_vintage(k, key): float(v) for key, v in cells.items()}
        for k, cells in ref.items()
    }
    out: dict[str, tuple] = {}
    for name in model.var_names():
        cells = by_name.get(name.lower())
        if cells is None:
            continue
        worst_abs = worst_rel = 0.0
        for key in model.var_cells(name, year):
            if key not in cells:
                continue
            a, b = model.value(name, key, year), cells[key]
            d = abs(a - b)
            worst_abs = max(worst_abs, d)
            worst_rel = max(worst_rel, d / max(abs(b), 1e-300) if b else d)
        out[name] = (worst_abs, worst_rel)
    return out


@pytest.mark.slow
@pytest.mark.skip(reason=STOPPED)
def test_second_run_identical(bau_path: Path) -> None:
    """Two runs give the same 2015 vector, bit for bit."""
    first, second = (Exercise(ManageTemplate(bau_path=bau_path)) for _ in range(2))
    first.run()
    second.run()
    assert _vector(first.model) == _vector(second.model)


@pytest.mark.slow
@pytest.mark.skip(reason=STOPPED)
def test_gams_parity_measure(bau_path: Path, dict_path: Path) -> None:
    exercise = Exercise(ManageTemplate(bau_path=bau_path))
    codes = exercise.run()
    assert codes[YEAR]["code"] == "optimal", codes
    model = exercise.model
    walras = model.value("walras", (), YEAR)
    assert abs(walras) < 1e-8 * model.value("gdpmp", (), YEAR)
    lines = []
    for label, ref in (
        ("nlpec-ipopt", gams_levels(bau_path, YEAR)),
        ("path", _path_levels(dict_path)),
    ):
        for name, (a, r) in sorted(_measure(model, ref).items()):
            lines.append(f"{YEAR} {label:12s} {name:20s} abs {a:.3e} rel {r:.3e}")
    for name, (a, r) in sorted(
        _measure(model, gams_levels(bau_path, "2014"), "2014").items()
    ):
        lines.append(f"2014 nlpec-ipopt  {name:20s} abs {a:.3e} rel {r:.3e}")
    MEASURED.write_text("\n".join(lines) + "\n")
