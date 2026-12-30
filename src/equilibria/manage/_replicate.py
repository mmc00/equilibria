"""replicate() of the manage door: a recorded GAMS run through the door, every
cell of both years against GAMS with ``equilibria.compare`` and the ``manage``
map (the call and tolerance of ``tests/templates/manage``)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from equilibria.compare.mapping import Mapping
from equilibria.compare.report import Report, compare
from equilibria.core.exercise import Exercise
from equilibria.manage._shock import shock
from equilibria.sources import SourceError, reference
from equilibria.templates.manage.closure import MANAGEClosureConfig
from equilibria.templates.manage.data import GDX, load_manage
from equilibria.templates.manage.parity import families, gdx_solution, model_solution
from equilibria.templates.manage.shocks import SHOCKS, manage_shock_year, sign_flips
from equilibria.templates.manage.template import MANAGE

YEARS = ("2014", "2015")
SHOCKS_DIR = "data/manage/gha_gtap9_shocks/"


def experiments() -> tuple[str, ...]:
    """The recorded GAMS runs: the baseline and each shock file."""
    return ("baseline", *SHOCKS)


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


def _shock_gdx(name: str) -> Path:
    try:
        return reference("gha_gtap9_shocks", "gams", shock=name) / GDX
    except SourceError as e:
        raise FileNotFoundError(
            f"the GAMS run of shock {name!r} is not here: the recorded runs live in "
            f"the repository's {SHOCKS_DIR} folder (a checkout of equilibria)"
        ) from e


def replicate(
    experiment: str, *, backend: Literal["pyomo", "family"] = "pyomo"
) -> MANAGEReplication:
    """Run ``experiment`` (one of :func:`experiments`) through the door on
    ``backend`` and compare both years with its GAMS run, every cell."""
    if experiment not in experiments():
        raise ValueError(
            f"unknown experiment {experiment!r}; recorded: {', '.join(experiments())}"
        )
    data = load_manage()
    assert data.path is not None  # load_manage always sets it
    if experiment == "baseline":
        gdx = data.path
        ex = Exercise(MANAGE(dataset=data, backend=backend))
    else:
        gdx = _shock_gdx(experiment)
        s = SHOCKS[experiment]
        closure = MANAGEClosureConfig.baseline().holding(s, data)
        ex = Exercise(
            MANAGE(dataset=data, closure=closure, backend=backend),
            manage_shock_year(steps=s.steps),
            shock=shock(s, data, closure),
        )
    ex.run()
    reports = {
        year: compare(
            model_solution(ex.model, gdx, years=(year,)),
            gdx_solution(gdx, families(ex.model)),
            Mapping.builtin("manage"),
            reference="b",
        )
        for year in YEARS
    }
    flips = len(sign_flips(ex.model, *YEARS))
    return MANAGEReplication(experiment, reports, flips)
