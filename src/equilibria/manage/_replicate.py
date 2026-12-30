"""replicate() of the manage door: a recorded GAMS run through the door, every
cell of every year against GAMS with ``equilibria.compare`` and the ``manage``
map (the call and tolerance of ``tests/templates/manage``)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

from equilibria.compare.report import Report, compare
from equilibria.core.exercise import Exercise
from equilibria.manage._shock import shock
from equilibria.sources import SourceError, reference
from equilibria.templates.manage.closure import MANAGEClosureConfig
from equilibria.templates.manage.data import GDX, load_manage
from equilibria.templates.manage.parity import (
    YEARLESS,
    compare_map,
    families,
    gdx_solution,
    model_solution,
)
from equilibria.templates.manage.recipe import manage_years
from equilibria.templates.manage.shocks import (
    SHOCKS,
    manage_shock_year,
    policy_exercise,
    sign_flips,
    target_exercise,
)
from equilibria.templates.manage.template import MANAGE

Backend = Literal["pyomo", "family"]
SHOCKS_DIR = "data/manage/gha_gtap9_shocks/"
POLICY_DIR = "data/manage/gha_gtap9_policy_years/"
#: The recorded runs of several years: the baseline, two shocks that start in 2016
#: and stay, and an emission target.
YEAR_RUNS = ("baseline_2030", "vat_up_2016", "agri_labour_2016", "ghg_target_10")
LAST = 2030


def experiments() -> tuple[str, ...]:
    """The recorded GAMS runs: 2015 only (the baseline and each shock file), then the
    ones that go to 2030."""
    return ("baseline", *SHOCKS, *YEAR_RUNS)


@dataclass
class MANAGEReplication:
    """One recorded run against GAMS: a ``compare`` report per year, and the
    free quantities and prices of the run that change sign (``sign_flips``)."""

    experiment: str
    reports: dict[str, Report]
    flips: int = 0

    def over_tolerance(self) -> list[tuple[Any, ...]]:
        """``(year, variable, *max_cell, max, cells_over)`` of every variable with
        a cell off the tolerance, and ``(year, "missing", in_a, in_b)`` when a
        cell has no pair; ``[]`` when the run replicates GAMS."""
        out: list[tuple[Any, ...]] = []
        for year, report in self.reports.items():
            o = report.overall
            if o["missing_in_a"] or o["missing_in_b"]:
                out.append((year, "missing", o["missing_in_a"], o["missing_in_b"]))
            for var, s in sorted(report.summary.items()):
                if s["passed"] != s["cells"]:
                    out.append(
                        (year, var, *s["max_cell"], s["max"], s["cells"] - s["passed"])
                    )
        return out

    def __repr__(self) -> str:
        parts = [
            f"{y}: {r.overall['passed']}/{r.overall['cells']} cells"
            for y, r in self.reports.items()
        ]
        return f"MANAGEReplication({self.experiment!r}; {'; '.join(parts)})"


def _recorded(name: str, folder: str, **key: Any) -> Path:
    try:
        return reference(Path(folder).name, "gams", shock=name, **key)
    except SourceError as e:
        raise FileNotFoundError(
            f"the GAMS run {name!r} is not here: the recorded runs live in "
            f"the repository's {folder} folder (a checkout of equilibria)"
        ) from e


def _one_year(experiment: str, backend: Backend) -> tuple[Exercise, Path]:
    data = load_manage()
    assert data.path is not None  # load_manage always sets it
    if experiment == "baseline":
        return Exercise(MANAGE(dataset=data, backend=backend)), data.path
    gdx = _recorded(experiment, SHOCKS_DIR) / GDX
    s = SHOCKS[experiment]
    closure = MANAGEClosureConfig.baseline().holding(s, data)
    ex = Exercise(
        MANAGE(dataset=data, closure=closure, backend=backend),
        manage_shock_year(steps=s.steps),
        shock=shock(s, data, closure),
    )
    return ex, gdx


def _years(experiment: str, backend: Backend, last: int) -> tuple[Exercise, Path]:
    data = load_manage("gha_gtap9_years")
    assert data.path is not None  # load_manage always sets it
    base = MANAGE(dataset=data, backend=backend)
    if experiment == "baseline_2030":
        return Exercise(base, manage_years(last)), data.path
    run = _recorded(
        experiment, POLICY_DIR,
        form="mcp", task="simulation", year=LAST, mcp_solver="nlpec-ipopt",
    )  # fmt: skip
    gdx = run / f"GHA_{experiment}.gdx"
    if experiment == "ghg_target_10":
        return target_exercise(0.10, last, base), gdx
    return policy_exercise(SHOCKS[experiment[: -len("_2016")]], 2016, last, base), gdx


def replicate(
    experiment: str, *, backend: Backend = "pyomo", last: int | None = None
) -> MANAGEReplication:
    """Run ``experiment`` (one of :func:`experiments`) through the door on ``backend``
    and compare every year with its GAMS run, every cell. The runs of several years
    go to 2030, or to ``last``; ``backend="family"`` is the fast one there.

    ``interest`` in 2017 is over the tolerance, by up to 2e-5, in ``baseline_2030`` and
    ``ghg_target_10``: GAMS's own row is loose there."""
    if experiment not in experiments():
        raise ValueError(
            f"unknown experiment {experiment!r}; recorded: {', '.join(experiments())}"
        )
    if experiment in YEAR_RUNS:
        ex, gdx = _years(experiment, backend, LAST if last is None else last)
    elif last is None:
        ex, gdx = _one_year(experiment, backend)
    else:
        raise ValueError(
            f"{experiment!r} is a run of 2015 only: last= is for {', '.join(YEAR_RUNS)}"
        )
    ex.run()
    ex.require_solved()
    model: Any = ex.model
    names, mapping = families(model), compare_map(model)
    if experiment in YEAR_RUNS:
        # GAMS has one level of these, the last solve's: no year to compare it with
        names = tuple(n for n in names if n not in YEARLESS)
        mapping = replace(
            mapping,
            variables=tuple(v for v in mapping.variables if v.name not in YEARLESS),
            cell_exclusions=tuple(
                e for e in mapping.cell_exclusions if e.variable not in YEARLESS
            ),
        )
    gams = gdx_solution(gdx, names)
    reports = {
        year: compare(
            model_solution(model, gdx, years=(year,)), gams, mapping, reference="b"
        )
        for year in model.periods
    }
    flips = sum(len(sign_flips(model, a, b)) for a, b in pairwise(model.periods))
    return MANAGEReplication(experiment, reports, flips)
