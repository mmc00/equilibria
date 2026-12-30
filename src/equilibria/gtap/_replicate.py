"""``replicate`` of the GTAP v7 door: run a recorded GEMSIM run and compare it.

The recorded runs (``run.cmf``, ``updated.har`` and sltoht's levels) live in the
repository ``data/gtap7/`` folder, not in the package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from equilibria.compare import Report
from equilibria.sources import dataset_dir

# The shock in steps, as GEMPACK's Gragg walks it (scripts/gtap/run_burfisher.py).
SHOCK_STEPS = (0.25, 0.5, 0.75, 1.0)


@dataclass
class GTAPReplication:
    """The comparison of one run; ``over_tolerance()`` lists the cells past their
    tolerance (``gtap7.yaml``) and the cells one side lacks."""

    report: Report

    def over_tolerance(self) -> list[str]:
        r = self.report
        return [
            f"{c.variable}{c.index} {c.period}: {c.a:.6g} vs GEMPACK {c.b:.6g}"
            for c in r.cells
            if not c.passed
        ] + [
            f"{u.variable}{u.index} {u.period}: missing in {u.missing_in}"
            for u in r.unmatched
        ]


def recorded_exercise(
    dataset: str,
    experiment: str,
    *,
    backend: Literal["pyomo", "family"] = "pyomo",
    camera: Any = None,
) -> Any:
    """The exercise of a recorded GEMSIM run, not run yet: see :func:`replicate`, which
    runs it and compares it."""
    from equilibria.core.exercise import Exercise
    from equilibria.gtap._load import load
    from equilibria.gtap._shock import shock
    from equilibria.templates.gtap.cmf import experiments, read_cmf, run_dir
    from equilibria.templates.gtap.recipe import gtap_static
    from equilibria.templates.gtap.template import GTAP

    recorded = experiments(dataset)
    if not recorded:
        raise FileNotFoundError(
            f"gtap: no recorded GEMSIM runs of {dataset}: they live in the repository "
            f"folder data/gtap7/{dataset}/ (not in the package)"
        )
    if experiment not in recorded:
        raise FileNotFoundError(
            f"gtap: {dataset} has no recorded run {experiment!r}; recorded: "
            f"{', '.join(recorded)}"
        )
    folder = dataset_dir(dataset)
    run = read_cmf(run_dir(dataset, experiment), load(str(folder)))
    params = load(str(folder), prm=run.prm)
    return Exercise(
        GTAP(
            params,
            run.closure,
            residual_region=list(params.sets.r)[-1],
            backend=backend,
        ),
        gtap_static(
            "gtap", solve_check=True, mute_welfare=True, shock_steps=SHOCK_STEPS
        ),
        shock=shock(run.shock, params, run.closure),
        camera=camera,
    )


def replicate(
    dataset: str,
    experiment: str,
    *,
    backend: Literal["pyomo", "family"] = "pyomo",
) -> GTAPReplication:
    """Run the recorded GEMSIM run ``experiment`` of ``dataset`` (its parameter file,
    closure and shock, read from its ``run.cmf``) on ``backend`` and compare every
    cell with GEMSIM's, in levels. ``.over_tolerance()`` is empty when the run
    replicates GEMSIM.

    Raises ``FileNotFoundError`` when the dataset has no recorded runs here (a pip
    install: they live in the repository ``data/gtap7/`` folder) or ``experiment``
    is not one of them, and ``NotImplementedError`` for a run the door cannot express
    (``templates/gtap/cmf.py``)."""
    from equilibria.templates.gtap.parity import compare_run

    ex = recorded_exercise(dataset, experiment, backend=backend)
    ex.run()
    return GTAPReplication(compare_run(ex, dataset, experiment))
